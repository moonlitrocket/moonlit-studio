# Moonlit Studio: joins parts onto a body model (a head on the neck, hands on the arms), finds its skeleton,
# lets you change its pose and fits clothes on it. The page (index.html) shows the models in 3D and only sends
# requests; every step that changes a model runs here, in Blender, in the background (the scripts in blender/).
#
# Run it with: python studio.py   then open http://localhost:8770. It needs Blender. Only this computer can reach it,
# and there is one project (jobs/current).
#
# The library (library/<kind>/<id>): your own ready bodies, heads, hands and clothes, to pick with one click. Add one with:
#   python studio.py library add <body|head|hand_left|hand_right|clothes> <model file> [its pictures...] [--name "Name"]
#   python studio.py library list          python studio.py library remove <kind> <id>
#
# A project folder holds:
#   body, head, hand_left, hand_right, clothes    the uploaded files (in/), the prepared model.glb and info.json
#   kept.json                                     the parts already joined onto the body and kept
#   out                                           a join that waits to be kept: joined.glb
#   skeleton                                      skeleton.json, pose.json, the bendable model (posed.*), clothes on it (clothed.*)

import ctypes
import glob
import hashlib
import http.client
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import webbrowser
import zlib
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
PAGE = os.path.join(HERE, "index.html")
LOCAL_JOB = os.path.join(HERE, "jobs", "current")      # the project
HOST = "127.0.0.1"
MAX_FILE = 400 << 20               # the biggest file a user may send
ctx = threading.local()            # the folder the request works in


def job_dir():
    return getattr(ctx, "dir", LOCAL_JOB)
SCRIPTS = os.path.join(HERE, "blender")
sys.path.append(SCRIPTS)
import teeth                       # (plain Python: the teeth and the tongue change while a slider moves)
PORT = 8770
SLOTS = ("body", "head", "hand_left", "hand_right")
PARTS = SLOTS[1:]                  # what can be joined onto the body; each has its own tab on the page
MODEL_TYPES = (".glb", ".gltf", ".fbx", ".obj")
BLENDER_PLACES = [
    os.environ.get("BLENDER_EXE", ""),
    r"C:\Program Files\Blender Foundation\Blender 5.0\blender.exe",
    r"C:\Program Files\Blender Foundation\Blender 4.5\blender.exe",
    r"C:\Program Files\Blender Foundation\Blender 4.4\blender.exe",
    "/opt/blender/blender",
    "/usr/bin/blender",
]
BLENDER_TESTED = (5, 0)                                         # the version everything is tested with
BLENDER_PICK = os.path.join(HERE, "jobs", "blender.json")       # where the user said Blender is

class Turn:
    """One Blender job at a time for the whole server; whoever comes second is told they wait"""
    def __init__(self):
        self.lock = threading.Lock()

    def __enter__(self):
        if not self.lock.acquire(blocking=False):
            progress["text"] = "Waiting for another job to finish"
            self.lock.acquire()
        return self

    def __exit__(self, *args):
        self.lock.release()


class Progress:
    """The line the page shows while a job runs: each user sees only their own"""
    def __init__(self):
        self.text = {}

    def __setitem__(self, key, value):
        self.text[getattr(ctx, "user", "local")] = value

    def __getitem__(self, key):
        return self.text.get(getattr(ctx, "user", "local"), "")


lock = Turn()
progress = Progress()


def read_json(path, default):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def write_json(path, data):
    with open(path + ".new", "w", encoding="utf-8") as f:
        json.dump(data, f)
    os.replace(path + ".new", path)


def blender_exe():
    """The Blender that does the work, or None: the one the user pointed at, the usual places, then any other version"""
    places = [BLENDER_PLACES[0], str(read_json(BLENDER_PICK, {}).get("path", ""))] + BLENDER_PLACES[1:]
    for root in (os.environ.get("ProgramFiles"), os.environ.get("ProgramFiles(x86)")):
        if root:
            places += sorted(glob.glob(os.path.join(root, "Blender Foundation", "Blender *", "blender.exe")), reverse=True)
            places.append(os.path.join(root, "Steam", "steamapps", "common", "Blender", "blender.exe"))
    places += sorted(glob.glob(os.path.join(HERE, "blender-*", "blender.exe")), reverse=True)
    for path in places:
        if path and os.path.isfile(path):
            return path
    return None


def blender_check():
    """What the page's Blender sign shows. Blender is really started once, with nothing in it, to see that it works (a few seconds)"""
    exe = blender_exe()
    answer = {"found": exe is not None, "works": False, "version": "", "tested": False, "wanted": "%d.%d" % BLENDER_TESTED}
    if exe is None:
        return answer
    answer["path"] = exe
    try:
        proc = subprocess.run([exe, "-b", "--factory-startup", "--python-exit-code", "1", "--python-expr",
                               "import bpy, numpy; print('READY ' + '.'.join(map(str, bpy.app.version)))"],
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", timeout=90)
        ready = re.search(r"^READY ([\d.]+)", proc.stdout, re.M)
        if ready:
            answer.update(works=True, version=ready.group(1), tested=ready.group(1).startswith(answer["wanted"] + "."))
    except (OSError, subprocess.TimeoutExpired):
        pass
    return answer


def blender_pick(path):
    """Keeps the place of Blender the user gave: blender.exe itself, or the folder it is in. Returns what is wrong, or None"""
    path = os.path.abspath(path.strip().strip('"'))
    if os.path.isdir(path):
        path = os.path.join(path, "blender.exe" if os.name == "nt" else "blender")
    if os.path.basename(path).lower() not in ("blender.exe", "blender") or not os.path.isfile(path):
        return "There is no blender.exe there. Copy the full path of the file blender.exe."
    os.makedirs(os.path.dirname(BLENDER_PICK), exist_ok=True)
    write_json(BLENDER_PICK, {"path": path})
    return None


def this_computer():
    """What the page warns about when it is small: the memory and the free disk space, in GB (None: not known)"""
    facts = {"memory": None, "disk": None}
    try:
        if os.name == "nt":
            class Memory(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in ("total", "free", "a", "b", "c", "d", "e")]
            memory = Memory(length=ctypes.sizeof(Memory))
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):
                facts["memory"] = round(memory.total / (1 << 30), 1)
        else:
            facts["memory"] = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / (1 << 30), 1)
        facts["disk"] = round(shutil.disk_usage(job_dir()).free / (1 << 30), 1)
    except (OSError, ValueError, AttributeError):
        pass
    return facts


def open_page():
    """python studio.py --open: opens the page in the browser. When the studio runs already, that one is shown and True
    comes back; when another program has the port, the next free one is taken."""
    global PORT
    for port in range(PORT, PORT + 20):
        with socket.socket() as probe:
            probe.settimeout(1)
            if probe.connect_ex(("127.0.0.1", port)):
                PORT = port
                threading.Timer(1, webbrowser.open, ["http://localhost:{}".format(port)]).start()
                return False
        try:
            answer = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            answer.request("GET", "/")
            if b"<title>Moonlit Studio</title>" in answer.getresponse().read(4000):
                print("The studio is open already: http://localhost:{}".format(port))
                webbrowser.open("http://localhost:{}".format(port))
                return True
        except (OSError, http.client.HTTPException):
            pass
    return False


class HeavyTurn:
    """One heavy job at a time on this computer, over all the studios that run on it: a full character takes about 9 GB,
    and two at once can run the computer out of memory. The others wait their turn."""

    def __enter__(self):
        self.file = open(os.path.join(tempfile.gettempdir(), "moonlit_studio_turn.lock"), "a+b")
        while not self.take():
            progress["text"] = "Waiting for another job to finish"
            time.sleep(0.5)
        return self

    def take(self):
        try:
            if os.name == "nt":
                import msvcrt
                self.file.seek(0)
                msvcrt.locking(self.file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except OSError:
            return False

    def __exit__(self, *_):
        self.file.close()               # (closing the file gives the turn back, also when the studio is stopped)


def stopped_why(tail):
    """What to tell the person when Blender stopped without a result"""
    text = "\n".join(tail[-60:])
    if "crash.txt" in text or "MemoryError" in text or "bad_alloc" in text or "Malloc returns null" in text:
        return "The computer probably ran out of memory, so this step was stopped. Nothing you made is lost. Close other programs, then press the button again."
    return "Blender stopped with an error. The details are in the project's last_log.txt."


def run_blender(script, args, blend=None, folder=SCRIPTS, plain=False):
    """Runs one Blender script; returns (ok, result dict or error text). blend: a .blend to open first.
    plain: a script without STEP / RESULT lines: ok when Blender ends well, and the result is its output."""
    exe = blender_exe()
    if exe is None:
        return False, "Blender was not found on this computer."
    cmd = [exe, "-b"] + ([blend] if blend else ["--factory-startup"]) + ["--python-exit-code", "1", "--python", os.path.join(folder, script), "--"] + args
    result, failed, tail = None, None, []
    with HeavyTurn():
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                                env=dict(os.environ, STUDIO_FAST=os.path.join(job_dir(), "fast")))
        for line in proc.stdout:
            line = line.rstrip()
            if line.startswith("STEP "):
                progress["text"] = line[5:]
            elif line.startswith("RESULT "):
                result = json.loads(line[7:])
            elif line.startswith("FAIL "):
                failed = line[5:]
            tail.append(line)
            tail = tail[-200:]
        proc.wait()
    with open(os.path.join(job_dir(), "last_log.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(tail))
    if plain:
        if proc.returncode == 0:
            return True, tail
        # such a script stops with one plain line that says why
        why = [t for t in tail if t.strip() and not t.startswith(("Blender ", "Read ", "Error: Python: SystemExit", "Traceback", "  "))]
        if "crash.txt" in "\n".join(tail[-60:]):
            return False, stopped_why(tail)
        return False, why[-1] if why else "Blender stopped with an error. The details are in the project's last_log.txt."
    progress["text"] = ""
    if failed:
        return False, failed
    if result is None:
        return False, stopped_why(tail)
    return True, result


# ---------------------------------------------------------------- lighter copies for the screen
# The page may ask for a lighter copy of a model (?view=light or balanced). It is only looked at: every job, and every
# download, uses the full model. (triangles of a whole character, of one loose part or piece of clothing,
# widest colour picture, widest other picture)
VIEWS = {"light": (500000, 250000, 2048, 1024), "balanced": (1500000, 750000, 4096, 2048)}
VIEW_SMALL = 20 << 20               # a file smaller than this is light enough as it is
VIEW_KEEP = 12                     # how many copies a project keeps
view_lock = threading.Lock()       # one copy is made at a time


def model_mark(path):
    """A name made from what is in the file, so the same model is known again after an undo or from the library"""
    size = os.path.getsize(path)
    mark = hashlib.sha1(str(size).encode("ascii"))
    with open(path, "rb") as f:
        for i in range(64):
            f.seek(max(0, size - 4096) * i // 63)
            mark.update(f.read(4096))
    return mark.hexdigest()


def library_views():
    return os.path.join(LIBRARY, "views")


def view_copy(path, view, whole, folder=None):
    """The lighter copy of a model, made when there is none yet. The model itself when a copy cannot be made."""
    if view not in VIEWS or not os.path.isfile(path) or os.path.getsize(path) < VIEW_SMALL:
        return path
    name = "{}_{}.glb".format(model_mark(path), view)
    ready = os.path.join(library_views(), name)
    if os.path.isfile(ready):
        return ready
    folder = folder or os.path.join(job_dir(), "view")
    copy = os.path.join(folder, name)
    with view_lock:
        if os.path.isfile(copy):
            os.utime(copy)
            return copy
        os.makedirs(folder, exist_ok=True)
        fresh = copy + ".new"
        all_of_it, part, colour, other = VIEWS[view]
        proc = subprocess.run([blender_exe(), "-b", "--factory-startup", "--python-exit-code", "1", "--python", os.path.join(SCRIPTS, "lighter.py"), "--",
                               path, fresh, str(all_of_it if whole else part), str(colour), str(other)],
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        if proc.returncode or "RESULT " not in proc.stdout or not os.path.isfile(fresh):
            print("No lighter copy of {}:\n{}".format(path, proc.stdout[-1500:]), flush=True)
            if os.path.isfile(fresh):
                os.remove(fresh)
            return path
        os.replace(fresh, copy)
        if folder != library_views():
            old = sorted((os.path.join(folder, n) for n in os.listdir(folder)), key=os.path.getmtime)
            for extra in old[:-VIEW_KEEP]:
                try:
                    os.remove(extra)
                except OSError:
                    pass                    # (being sent right now)
    return copy


def library_light(kind, item):
    """Makes the lighter copies of a library part ahead of time, so nobody waits for them"""
    for view in VIEWS:
        view_copy(os.path.join(LIBRARY, kind, item, "model.glb"), view, kind == "body", library_views())


def library_tidy():
    """Takes away the copies of parts that are not in the library any more"""
    marks = {model_mark(os.path.join(LIBRARY, k, i["id"], "model.glb")) for k, items in library_list().items() for i in items}
    for name in os.listdir(library_views()) if os.path.isdir(library_views()) else []:
        if name.split("_")[0] not in marks:
            os.remove(os.path.join(library_views(), name))


def kept_parts(change=None):
    """The parts already on the body. change: a function that gets the list and returns the new one."""
    path = os.path.join(job_dir(), "kept.json")
    kept = [k for k in read_json(path, []) if k in PARTS]
    if change is not None:
        kept = change(kept)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(kept, f)
    return kept


def joined_part():
    """The part of the join that is waiting in out/ (joined, not yet kept), or None"""
    out = os.path.join(job_dir(), "out")
    if os.path.isfile(os.path.join(out, "joined.glb")) and os.path.isfile(os.path.join(out, "join_info.json")):
        part = read_json(os.path.join(out, "part.json"), {}).get("part")
        return part if part in PARTS else None
    return None


def pose_state():
    """The bendable model: "ready", "old" (the skeleton changed after it was built) or None"""
    folder = os.path.join(job_dir(), "skeleton")
    built, joints = os.path.join(folder, "posed.glb"), os.path.join(folder, "skeleton.json")
    if not os.path.isfile(built) or not os.path.isfile(joints):
        return None
    return "ready" if os.path.getmtime(built) >= os.path.getmtime(joints) else "old"


def clothed():
    """How many pieces of clothing the bendable model wears"""
    folder = os.path.join(job_dir(), "skeleton")
    if pose_state() != "ready" or not os.path.isfile(os.path.join(folder, "clothed.glb")):
        return 0
    return int(read_json(os.path.join(folder, "clothed.json"), {}).get("pieces", 0))


def worn_list():
    """The pieces the character wears, the top one first: [{"id": object name, "name": what the user knows it by}]"""
    count = clothed()
    known = read_json(os.path.join(job_dir(), "skeleton", "clothed.json"), {}).get("list")
    if count and isinstance(known, list) and len(known) == count:
        return known
    return [{"id": "Clothes%d" % i, "name": ""} for i in range(count, 0, -1)]       # dressed before the layers were there


UNDO_STEPS = 5         # how many brush jobs can be taken back, one after the other
CUT_SLOTS = ("body", "head", "hand_left", "hand_right")
BLINK_FILES = ("blink.json", "blink_preview.glb",      # the eye outlines (and whether a blink is made), the head that plays it
               "blink_parts.blend", "blink_parts.npz")  # the real eyes, their lids and lashes, for the downloads
FACE_MADE = 4                                                       # goes up when older expressions have to be made again
FACE_SPOTS = ("brow_in_R", "brow_mid_R", "brow_out_R", "brow_in_L", "brow_mid_L", "brow_out_L", "nose", "nose_R", "nose_L",
              "cheek_R", "cheek_L", "jaw_R", "jaw_L", "chin")               # faces.SPOTS: places the user can put right
FACE_FILES = ("face.json", "face_preview.glb", "face_parts.npz", "face_teeth.json")     # the expressions: where the mouth is, the head that plays them, the downloads' part


def undo_source(kind):
    """Where the things a kind of undo keeps are: (folder, file names or None for the whole folder).
    Kinds: "join" (the join being checked), "clothes" (the dressed character), "cut_<slot>" (a part before a cut),
    "blink" (the eye outlines and the blink made from them)"""
    if kind == "blink":
        return job_dir(), BLINK_FILES
    if kind == "join":
        return os.path.join(job_dir(), "out"), None
    if kind == "clothes":
        return os.path.join(job_dir(), "skeleton"), ("clothed.glb", "clothed.blend", "clothed.json")
    return os.path.join(job_dir(), kind[4:]), ("model.glb", "info.json", "kept_then.json")     # kept_then: a body's joined parts


def undo_folder(kind):
    return os.path.join(job_dir(), "undo", kind)


def undo_count(kind):
    return len(os.listdir(undo_folder(kind))) if os.path.isdir(undo_folder(kind)) else 0


def undo_clear(kind):
    shutil.rmtree(undo_folder(kind), ignore_errors=True)


def undo_keep(kind):
    """Keeps a copy of the join ("join": the whole out folder) or of the dressed character ("clothes") before a
    brush or smoothing job changes it; returns the copy, which undo_drop removes again if the job fails"""
    steps = sorted(os.listdir(undo_folder(kind)), key=int) if os.path.isdir(undo_folder(kind)) else []
    for old in steps[:max(0, len(steps) - UNDO_STEPS + 1)]:
        shutil.rmtree(os.path.join(undo_folder(kind), old), ignore_errors=True)
    copy = os.path.join(undo_folder(kind), str(int(steps[-1]) + 1 if steps else 1))
    folder, names = undo_source(kind)
    if names is None:
        shutil.copytree(folder, copy)
    else:
        os.makedirs(copy)
        for name in names:
            if os.path.isfile(os.path.join(folder, name)):
                shutil.copy2(os.path.join(folder, name), os.path.join(copy, name))
    return copy


def undo_back(kind):
    """Puts the newest kept copy back; False when there is none"""
    steps = sorted(os.listdir(undo_folder(kind)), key=int) if os.path.isdir(undo_folder(kind)) else []
    if not steps:
        return False
    copy = os.path.join(undo_folder(kind), steps[-1])
    folder, names = undo_source(kind)
    if names is None:
        shutil.rmtree(folder, ignore_errors=True)
        os.replace(copy, folder)
    else:
        for name in names:
            if os.path.isfile(os.path.join(folder, name)) and not os.path.isfile(os.path.join(copy, name)):
                os.remove(os.path.join(folder, name))       # it was not there yet when the copy was made
        for name in os.listdir(copy):
            os.replace(os.path.join(copy, name), os.path.join(folder, name))
        shutil.rmtree(copy, ignore_errors=True)
    return True


def blink_state():
    """The eye outlines of the project: {"eyes", "found", "made"}, or {} when the eyes were not looked for yet"""
    return read_json(os.path.join(job_dir(), "blink.json"), {})


def blink_forget():
    """The face changed: the eye outlines and the blink belong to the old one"""
    undo_clear("blink")
    for name in BLINK_FILES + FACE_FILES:
        if os.path.isfile(os.path.join(job_dir(), name)):
            os.remove(os.path.join(job_dir(), name))


def blink_args():
    """What export.py is told when the character has a blink: the eye outlines, and the real eyes when it has them"""
    state = blink_state()
    if not state.get("made"):
        return []
    path, kept = os.path.join(job_dir(), "blink_eyes.json"), os.path.join(job_dir(), "blink_parts")
    write_json(path, state["eyes"])
    if not state.get("real"):
        return ["blink=" + path]
    ready = not state.get("stale") and os.path.isfile(kept + ".blend") and os.path.isfile(kept + ".npz")
    return ["blink=" + path, "parts=" + (kept if ready else "new")]       # (a new skin colour: they are worked out again)


def face_state():
    """The expressions of the project: {"made", "look" (the teeth and the tongue), "mouth", "eyes", "found", "names", "opens", "spots", "pins", "recipe", "mix" ...}, or {} when there are none"""
    state = read_json(os.path.join(job_dir(), "face.json"), {})
    if state.get("made") and state.get("version") != FACE_MADE:
        state.update(stale=True, moved=True)    # made by an older studio: everything is worked out again
    return state


def face_stale(**more):
    """The head that plays the expressions shows something old: the page makes them again when its step is opened"""
    state = face_state()
    if state.get("made"):
        state.update(stale=True, **more)
        write_json(os.path.join(job_dir(), "face.json"), state)


def face_args():
    """What export.py is told when the character has expressions"""
    state, kept = face_state(), os.path.join(job_dir(), "face_parts.npz")
    if not state.get("made"):
        return []
    mix, look = os.path.join(job_dir(), "face_mix.json"), os.path.join(job_dir(), "face_look.json")
    write_json(mix, state.get("mix") or {})
    write_json(look, state.get("look") or {})
    more = ["mix=" + mix, "look=" + look]
    if not state.get("moved") and os.path.isfile(kept):
        return ["face=" + kept] + more
    path = os.path.join(job_dir(), "face_points.json")          # (the body has another size now: worked out again)
    write_json(path, {"eyes": state["eyes"], "mouth": state["mouth"], "pins": face_pins(state)})
    return ["face=" + path] + more


measured = {}                                                       # the teeth of the projects in use: {file: (when it was written, what is in it)}


def face_teeth(look):
    """The teeth and the tongue in this shape, for the page. None when this mouth does not open"""
    path = os.path.join(job_dir(), "face_teeth.json")
    if not os.path.isfile(path):
        return None
    when = os.path.getmtime(path)
    if measured.get(path, (0,))[0] != when:
        if len(measured) > 20:
            measured.clear()
        measured[path] = (when, read_json(path, {}))
    return teeth.packed(measured[path][1], look)


def face_pins(state):
    """The places of the face the user put right: {name: point}"""
    return {k: state["spots"][k] for k in state.get("pins") or [] if k in (state.get("spots") or {})}


def colour_changed():
    """The body has the same shape in another colour: the downloads, the bendable model and the head that plays the
    blink still show the old one. The joints, the pose and the blink's lines are kept; the rest is built again."""
    shutil.rmtree(os.path.join(job_dir(), "export"), ignore_errors=True)
    joints = os.path.join(job_dir(), "skeleton", "skeleton.json")
    if os.path.isfile(joints):
        os.utime(joints)                        # newer than the bendable model: pose_state() says "old"
    state = blink_state()
    if state.get("made"):
        state["stale"] = True                   # the page makes the blink again when its step is opened
        write_json(os.path.join(job_dir(), "blink.json"), state)
    face_stale()


def blink_resized(old, factor):
    """The body was made bigger or smaller: the lines on the eyes and the mouth go along with the face (old: the body's facts before)"""
    mid = [(old["low"][0] + old["high"][0]) / 2, (old["low"][1] + old["high"][1]) / 2, old["low"][2]]

    def along(x):
        if isinstance(x, dict):
            return {k: along(v) for k, v in x.items()}
        if isinstance(x, list) and len(x) == 3 and all(isinstance(v, (int, float)) for v in x):
            return [m + (v - m) * f for v, m, f in zip(x, mid, factor)]
        return [along(v) for v in x] if isinstance(x, list) else x

    state = face_state()
    if state.get("made"):
        face_stale(moved=True, eyes=along(state["eyes"]), mouth=along(state["mouth"]), spots=along(state.get("spots") or {}))
    state = blink_state()
    if not state:
        return
    for part in ("eyes", "guides"):
        if state.get(part):
            state[part] = along(state[part])
    undo_clear("blink")
    if state.get("made"):
        state["stale"] = True                   # the page makes the blink again when its step is opened
    write_json(os.path.join(job_dir(), "blink.json"), state)


def parts_cut(before, after):
    """Which joined parts a cut of the body took away (from the body's facts before and after it): a hand when the
    end of its arm is no longer where it was, the head when the body is clearly lower"""
    height = before["high"][2] - before["low"][2]
    gone = ["head"] if before["high"][2] - after["high"][2] > 0.02 * height else []
    for side in ("left", "right"):
        old, new = ((x.get("arms") or {}).get(side) for x in (before, after))
        if old and (not new or max(abs(a - b) for a, b in zip(old["end"], new["end"])) > 0.01 * height):
            gone.append("hand_" + side)
    return gone


def body_changed(face=True):
    """The body's shape changed: what was built on the old shape is forgotten (the blink only when the face changed)"""
    shutil.rmtree(os.path.join(job_dir(), "skeleton"), ignore_errors=True)
    shutil.rmtree(os.path.join(job_dir(), "export"), ignore_errors=True)
    undo_clear("clothes")
    if face:
        blink_forget()
    if os.path.isfile(os.path.join(job_dir(), "placing.json")):
        os.remove(os.path.join(job_dir(), "placing.json"))


def undress():
    undo_clear("clothes")
    for name in ("clothed.glb", "clothed.blend", "clothed.json"):
        if os.path.isfile(os.path.join(job_dir(), "skeleton", name)):
            os.remove(os.path.join(job_dir(), "skeleton", name))


def build_pose():
    """Makes the model the page can bend (and the files the clothes step needs); call with the lock held"""
    folder = os.path.join(job_dir(), "skeleton")
    fresh = os.path.join(folder, "posed_new.glb")
    ok, result = run_blender("pose_build.py", [os.path.join(job_dir(), "body", "model.glb"), os.path.join(folder, "skeleton.json"), fresh])
    if ok:
        undress()               # clothes were bound to the old bones
        for ext in (".blend", ".npz", ".glb"):
            os.replace(os.path.join(folder, "posed_new" + ext), os.path.join(folder, "posed" + ext))
    return ok, result


def slot_state(slot):
    info = os.path.join(job_dir(), slot, "info.json")
    if os.path.isfile(info) and os.path.isfile(os.path.join(job_dir(), slot, "model.glb")):
        with open(info, encoding="utf-8") as f:
            return json.load(f)
    return None


def start_slot(slot):
    """Empties a slot for a new model; a new body also forgets everything joined onto the old one"""
    shutil.rmtree(os.path.join(job_dir(), slot), ignore_errors=True)
    undo_clear("cut_" + slot)
    if slot == "body":
        undo_clear("join")
        undo_clear("clothes")
        blink_forget()
        shutil.rmtree(os.path.join(job_dir(), "skeleton"), ignore_errors=True)
        shutil.rmtree(os.path.join(job_dir(), "out"), ignore_errors=True)
        if os.path.isfile(os.path.join(job_dir(), "placing.json")):
            os.remove(os.path.join(job_dir(), "placing.json"))
        kept_parts(lambda kept: [])
    elif slot != "clothes":
        if joined_part() == slot:
            shutil.rmtree(os.path.join(job_dir(), "out"), ignore_errors=True)
        kept_parts(lambda kept: [k for k in kept if k != slot])


# ---------------------------------------------------------------- the library of ready parts
LIBRARY = os.path.join(HERE, "library")
KINDS = SLOTS + ("clothes",)


def library_list():
    found = {}
    for kind in KINDS:
        items = []
        folder = os.path.join(LIBRARY, kind)
        for name in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
            item = read_json(os.path.join(folder, name, "item.json"), None)
            if item and os.path.isfile(os.path.join(folder, name, "model.glb")):
                items.append({"id": name, "name": item.get("name", name), "picture": os.path.isfile(os.path.join(folder, name, "picture.png"))})
        found[kind] = items
    return found


def library_item(kind, item):
    """The folder of a library part, or None (the names come from a request, so they are checked)"""
    if kind not in KINDS or not re.fullmatch(r"[a-z0-9_-]{1,60}", item or ""):
        return None
    folder = os.path.join(LIBRARY, kind, item)
    return folder if os.path.isfile(os.path.join(folder, "model.glb")) else None


def library_add(kind, files, name):
    if kind not in KINDS:
        return "The kind is one of: " + ", ".join(KINDS)
    model = next((f for f in files if f.lower().endswith(MODEL_TYPES)), None)
    if model is None or not all(os.path.isfile(f) for f in files):
        return "Give a model file that exists (GLB, FBX or OBJ), then its pictures if it has loose ones."
    name = name or re.sub(r"[_-]+", " ", os.path.splitext(os.path.basename(model))[0]).strip()
    item = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:60] or "part"
    folder = os.path.join(LIBRARY, kind, item)
    shutil.rmtree(folder, ignore_errors=True)
    os.makedirs(os.path.join(folder, "in"))
    for f in files:
        shutil.copy(f, os.path.join(folder, "in"))
    ctx.dir = folder                    # the log of this run goes next to the part
    ok, result = run_blender("prepare.py", [os.path.join(folder, "in", os.path.basename(model)), os.path.join(folder, "model.glb")])
    if not ok:
        shutil.rmtree(folder, ignore_errors=True)
        return result
    result["name"] = name
    write_json(os.path.join(folder, "info.json"), result)
    write_json(os.path.join(folder, "item.json"), {"name": name})
    shutil.rmtree(os.path.join(folder, "in"), ignore_errors=True)
    ok, problem = run_blender("library_thumb.py", [os.path.join(folder, "model.glb"), os.path.join(folder, "picture.png")])
    library_light(kind, item)
    print("Added to the library: {} / {} ({}){}".format(kind, item, name, "" if ok else "   (no picture: " + str(problem) + ")"))
    return None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send_json(self, data, code=200):
        body = json.dumps(data).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_file(self, path, kind, download=None):
        if not os.path.isfile(path):
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(os.path.getsize(path)))
        self.send_header("Cache-Control", "no-store")
        if download:
            self.send_header("Content-Disposition", 'attachment; filename="{}"'.format(download))
        self.end_headers()
        with open(path, "rb") as f:
            shutil.copyfileobj(f, self.wfile, 1 << 20)

    def end_headers(self):
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "same-origin")
        super().end_headers()

    def own_page_only(self):
        """Refuses requests that another website's page makes to this server"""
        origin = self.headers.get("Origin")
        if not origin:
            return True
        allowed = urllib.parse.urlparse(origin).hostname in ("localhost", "127.0.0.1")
        if not allowed:
            self.send_error(403)
        return allowed

    def do_GET(self):
        url = urllib.parse.urlparse(self.path)
        query = urllib.parse.parse_qs(url.query)
        if url.path == "/":
            self.send_file(PAGE, "text/html; charset=utf-8")
        elif url.path == "/state":
            state = {slot: slot_state(slot) for slot in SLOTS}
            state.update(clothes=slot_state("clothes"),
                         joined=joined_part(), kept=kept_parts(), undo={"join": undo_count("join"), "clothes": undo_count("clothes"), "cut": {s: undo_count("cut_" + s) for s in CUT_SLOTS}, "blink": undo_count("blink")}, blink=blink_state(), face=face_state(), placing=read_json(os.path.join(job_dir(), "placing.json"), {}), blender=blender_exe() is not None, pc=this_computer(),
                         skeleton=os.path.isfile(os.path.join(job_dir(), "skeleton", "skeleton.json")), pose=pose_state(), clothed=clothed(), worn=worn_list())
            self.send_json(state)
        elif url.path == "/progress":
            self.send_json({"text": progress["text"]})
        elif url.path == "/blender":
            self.send_json(blender_check())
        elif url.path == "/files/pose/model.glb":
            view = query.get("view", [""])[0]
            worn = os.path.join(job_dir(), "skeleton", "clothed.glb")
            self.send_file(view_copy(worn if clothed() else os.path.join(job_dir(), "skeleton", "posed.glb"), view, True), "model/gltf-binary")
        elif url.path == "/files/character.glb":
            # the finished character: body, skeleton and clothes, at rest
            worn = os.path.join(job_dir(), "skeleton", "clothed.glb")
            self.send_file(worn if clothed() else os.path.join(job_dir(), "skeleton", "posed.glb"), "model/gltf-binary", "character.glb")
        elif url.path in ("/files/export/body.fbx", "/files/export/joined.fbx"):
            self.send_file(os.path.join(job_dir(), "export", url.path.rsplit("/", 1)[1]), "application/octet-stream", "character.fbx")
        elif url.path in ("/files/export/rigbody.fbx", "/files/export/clothes.fbx", "/files/export/rigbody.glb", "/files/export/clothes.glb"):
            file = url.path.rsplit("/", 1)[1]
            self.send_file(os.path.join(job_dir(), "export", file), "application/octet-stream" if file.endswith(".fbx") else "model/gltf-binary",
                           "character_" + ("body" if file.startswith("rigbody") else "clothes") + file[-4:])
        elif url.path in ("/files/export/body.glb", "/files/export/character.glb"):
            self.send_file(os.path.join(job_dir(), "export", url.path.rsplit("/", 1)[1]), "model/gltf-binary", "character.glb")
        elif url.path in ("/guide/blink", "/guide/face", "/guide/skeleton"):
            self.send_file(os.path.join(HERE, "guide", url.path[7:] + ".html"), "text/html; charset=utf-8")
        elif url.path in ("/guide/help_blink.jpg", "/guide/help_face.jpg", "/guide/help_skeleton.jpg"):
            self.send_file(os.path.join(HERE, "guide", url.path[7:]), "image/jpeg")
        elif url.path == "/files/blink.glb":
            view = query.get("view", [""])[0]
            self.send_file(view_copy(os.path.join(job_dir(), "blink_preview.glb"), view, True), "model/gltf-binary")
        elif url.path == "/files/face.glb":
            view = query.get("view", [""])[0]
            self.send_file(view_copy(os.path.join(job_dir(), "face_preview.glb"), view, True), "model/gltf-binary")
        elif url.path == "/files/character.fbx":
            self.send_file(os.path.join(job_dir(), "skeleton", "character.fbx"), "application/octet-stream", "character.fbx")
        elif url.path == "/library":
            self.send_json(library_list())
        elif url.path.startswith("/library/picture/"):
            parts = url.path.split("/")[3:]
            folder = library_item(*parts) if len(parts) == 2 else None
            if folder is None:
                self.send_error(404)
            else:
                self.send_file(os.path.join(folder, "picture.png"), "image/png")
        elif url.path == "/files/pose.json":
            self.send_json(read_json(os.path.join(job_dir(), "skeleton", "pose.json"), {}))
        elif url.path == "/files/skeleton.json":
            self.send_file(os.path.join(job_dir(), "skeleton", "skeleton.json"), "application/json")
        elif url.path in ["/files/{}/model.glb".format(slot) for slot in SLOTS + ("clothes",)] + ["/files/out/joined.glb"]:
            name, view = query.get("download", [None])[0], query.get("view", [""])[0]
            file = os.path.join(job_dir(), *url.path.split("/")[2:])
            self.send_file(file if name else view_copy(file, view, url.path.split("/")[2] in ("body", "out")), "model/gltf-binary",
                           re.sub(r"[^A-Za-z0-9_. -]", "", name) if name else None)
        else:
            self.send_error(404)

    def do_POST(self):
        if not self.own_page_only():
            return
        url = urllib.parse.urlparse(self.path)
        query = urllib.parse.parse_qs(url.query)
        slot = query.get("slot", [""])[0]
        length = int(self.headers.get("Content-Length", 0))
        if url.path != "/upload" and length > (1 << 20):
            self.send_json({"ok": False, "error": "That request is too big."}, 413)
            self.close_connection = True
            return

        if url.path == "/blender":
            # {"path": ...}: where Blender is on this computer, when it is not in a usual place
            wrong = blender_pick(str(json.loads(self.rfile.read(length).decode("utf-8") or "{}").get("path", "")))
            self.send_json({"ok": not wrong, "error": wrong})

        elif url.path == "/reset":
            # {"what": "all"} empties the project; {"what": "pose"} forgets the pose
            params = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            with lock:
                if params.get("what") == "all":
                    for name in os.listdir(job_dir()):
                        path = os.path.join(job_dir(), name)
                        shutil.rmtree(path, ignore_errors=True) if os.path.isdir(path) else os.remove(path)
                elif params.get("what") == "pose":
                    if os.path.isfile(os.path.join(job_dir(), "skeleton", "pose.json")):
                        os.remove(os.path.join(job_dir(), "skeleton", "pose.json"))
            self.send_json({"ok": True})

        elif url.path == "/export":
            # {"what": "character"} writes the finished character as an FBX (the GLB is always there);
            # "body" = the body as it is now, "joined" = the join that waits to be kept (both without a skeleton);
            # "rigbody" / "clothes" = only the body or only the clothes, each with the whole skeleton (nothing cut away)
            params = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            what = params.get("what", "character")
            glb_out = params.get("format") == "glb"         # only asked for when the character has a blink or expressions
            eyes = [] if what in ("joined", "clothes") else blink_args() + face_args()
            if params.get("cut") is True and what == "character" and clothed():
                eyes = eyes + ["cut"]                       # without what lies hidden under the clothes
            os.makedirs(os.path.join(job_dir(), "export"), exist_ok=True)
            if what in ("body", "joined"):
                glb = os.path.join(job_dir(), "out", "joined.glb") if what == "joined" else os.path.join(job_dir(), "body", "model.glb")
                if not os.path.isfile(glb):
                    self.send_json({"ok": False, "error": "There is no model to download yet."})
                    return
                os.makedirs(os.path.join(job_dir(), "export"), exist_ok=True)
                with lock:
                    progress["text"] = "Starting"
                    ok, result = run_blender("export.py", [os.path.join(job_dir(), "export", what + (".glb" if glb_out else ".fbx")), glb] + eyes)
                self.send_json({"ok": True, "result": result} if ok else {"ok": False, "error": result})
                return
            folder = os.path.join(job_dir(), "skeleton")
            if pose_state() != "ready" or not os.path.isfile(os.path.join(folder, "posed.blend")):
                self.send_json({"ok": False, "error": "Open the Pose step once first, so the character has its skeleton."})
                return
            base = os.path.join(folder, "clothed.blend" if clothed() else "posed.blend")
            if what in ("rigbody", "clothes"):
                if not clothed():
                    self.send_json({"ok": False, "error": "Fit a piece of clothing first."})
                    return
                target = os.path.join(job_dir(), "export", what + (".glb" if glb_out else ".fbx"))
                eyes = eyes + ["only=" + ("body" if what == "rigbody" else "clothes")]
            else:
                target = os.path.join(job_dir(), "export", "character.glb") if glb_out else os.path.join(folder, "character.fbx")
            with lock:
                progress["text"] = "Starting"
                ok, result = run_blender("export.py", [target] + eyes, blend=base)
            self.send_json({"ok": True, "result": result} if ok else {"ok": False, "error": result})

        elif url.path == "/upload" and slot in SLOTS + ("clothes",):
            # one file of the model (the model itself, or one of its pictures); first=1 starts the slot afresh
            if length > MAX_FILE:
                self.send_json({"ok": False, "error": "This file is too big."}, 413)
                self.close_connection = True
                return
            folder = os.path.join(job_dir(), slot, "in")
            if query.get("first", ["0"])[0] == "1":
                start_slot(slot)
            os.makedirs(folder, exist_ok=True)
            name = re.sub(r"[^A-Za-z0-9_. -]", "_", os.path.basename(query.get("name", ["file"])[0]))
            with open(os.path.join(folder, name), "wb") as f:
                left = length
                while left > 0:
                    chunk = self.rfile.read(min(left, 1 << 20))
                    if not chunk:
                        break
                    f.write(chunk)
                    left -= len(chunk)
            self.send_json({"ok": True})

        elif url.path == "/resize":
            # {"width", "height", "size"}: changes the size of the body, with everything joined onto it
            params = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            info = slot_state("body")
            if not info or joined_part():
                self.send_json({"ok": False, "error": "Load a body first." if not info else "Keep or undo the join first."})
                return
            size, wide, tall = (min(4.0, max(0.25, float(params.get(k, 1)))) for k in ("size", "width", "height"))
            body = os.path.join(job_dir(), "body")
            with lock:
                undo_clear("cut_body")
                progress["text"] = "Starting"
                ok, result = run_blender("resize.py", [os.path.join(body, "model.glb"), os.path.join(body, "sized.glb"),
                                                       str(size * wide), str(size * wide), str(size * tall)])
                if ok:
                    # the facts of the body (neck, arm ends) are found again on the new shape
                    ok, result = run_blender("prepare.py", [os.path.join(body, "sized.glb"), os.path.join(body, "model_new.glb")])
                if ok:
                    os.replace(os.path.join(body, "model_new.glb"), os.path.join(body, "model.glb"))
                    result["name"] = info.get("name", "body")
                    write_json(os.path.join(body, "info.json"), result)
                    blink_resized(info, (size * wide, size * wide, size * tall))
                    shutil.rmtree(os.path.join(job_dir(), "skeleton"), ignore_errors=True)
                    shutil.rmtree(os.path.join(job_dir(), "export"), ignore_errors=True)
                    if os.path.isfile(os.path.join(job_dir(), "placing.json")):
                        os.remove(os.path.join(job_dir(), "placing.json"))       # the old measures no longer hold
                if os.path.isfile(os.path.join(body, "sized.glb")):
                    os.remove(os.path.join(body, "sized.glb"))
            self.send_json({"ok": True, "info": result} if ok else {"ok": False, "error": result})

        elif url.path == "/blink":
            # {"find": true} looks for the eyes and proposes their outlines; {"eyes": {...}} makes the blink from the
            # outlines (the model's own axes), with real eyes when "real" is true; {"undo": true} takes the last one back; {"remove": true} takes the blink off
            params = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            body = os.path.join(job_dir(), "body")
            if not slot_state("body") or joined_part():
                self.send_json({"ok": False, "error": "Keep or undo the join first." if joined_part() else "Load the body first."})
                return
            if params.get("undo"):
                with lock:
                    ok = undo_back("blink")
                    face_stale()
                self.send_json({"ok": True, "blink": blink_state(), "undo": undo_count("blink")} if ok
                               else {"ok": False, "error": "There is nothing to undo."})
                return
            if params.get("guides"):
                # {"guides": true}: where the eyebrows are, for a project whose eyes were found before that was looked for
                state = blink_state()
                if not state.get("eyes"):
                    self.send_json({"ok": False, "error": "The eyes were not found yet."})
                    return
                work, small = os.path.join(job_dir(), "blink_work.json"), os.path.join(job_dir(), "blink_preview.glb")
                with lock:
                    progress["text"] = "Starting"
                    write_json(work, state["eyes"])
                    ok, result = run_blender("blink.py", ["guides", small if state.get("made") and os.path.isfile(small) else os.path.join(body, "model.glb"), work])
                    os.remove(work)
                    if ok:
                        state.update(result)
                        write_json(os.path.join(job_dir(), "blink.json"), state)
                self.send_json({"ok": True, "blink": blink_state(), "undo": undo_count("blink")} if ok else {"ok": False, "error": result})
                return
            if params.get("remove") or params.get("find"):
                with lock:
                    progress["text"] = "Starting"
                    ok, result = True, {}
                    if params.get("find"):
                        ok, result = run_blender("blink.py", ["find", os.path.join(body, "model.glb"), os.path.join(body, "info.json")])
                    if ok:
                        if blink_state():
                            undo_keep("blink")
                        for name in BLINK_FILES[1:]:
                            if os.path.isfile(os.path.join(job_dir(), name)):
                                os.remove(os.path.join(job_dir(), name))
                        state = blink_state()
                        state.update(made=False, **result)
                        write_json(os.path.join(job_dir(), "blink.json"), state)
                        face_stale()
                        shutil.rmtree(os.path.join(job_dir(), "export"), ignore_errors=True)
                self.send_json({"ok": True, "blink": blink_state(), "undo": undo_count("blink")} if ok else {"ok": False, "error": result})
                return
            try:
                # an eye is two lines drawn across it: "top" along the upper lid's edge, "bottom" along the lower one
                eyes = {}
                for side in ("L", "R"):
                    eye = {k: [[float(v) for v in q[:3]] for q in params["eyes"][side][k][:200]] for k in ("top", "bottom")}
                    if any(len(line) < 2 or any(len(q) != 3 for q in line) for line in eye.values()):
                        raise ValueError
                    brow = ((blink_state().get("guides") or {}).get(side) or {}).get("brow")
                    if brow:
                        eye["brow"] = brow              # the skin that moves stops below it
                    eyes[side] = eye
            except (KeyError, TypeError, ValueError, AttributeError):
                self.send_json({"ok": False, "error": "The two lines across each eye are missing."})
                return
            work, fresh = os.path.join(job_dir(), "blink_work.json"), os.path.join(job_dir(), "blink_new.glb")
            write_json(work, eyes)
            with lock:
                progress["text"] = "Starting"
                real, parts = bool(params.get("real")), os.path.join(job_dir(), "blink_new")
                ok, result = run_blender("blink.py", ["make", os.path.join(body, "model.glb"), work, fresh] + ([parts] if real else []))
                if ok:
                    if blink_state():
                        undo_keep("blink")
                    os.replace(fresh, os.path.join(job_dir(), "blink_preview.glb"))
                    for end in (".blend", ".npz"):
                        kept = os.path.join(job_dir(), "blink_parts" + end)
                        if real:
                            os.replace(parts + end, kept)
                        elif os.path.isfile(kept):
                            os.remove(kept)
                    state = blink_state()
                    state.update(eyes=result.get("eyes") or eyes, made=True, real=real)
                    state.pop("stale", None)
                    write_json(os.path.join(job_dir(), "blink.json"), state)
                    face_stale()
                    shutil.rmtree(os.path.join(job_dir(), "export"), ignore_errors=True)
                for name in (work, fresh, parts + ".blend", parts + ".npz", parts + "_look.png"):
                    if os.path.isfile(name):
                        os.remove(name)
            self.send_json({"ok": True, "blink": blink_state(), "result": result, "undo": undo_count("blink")} if ok
                           else {"ok": False, "error": result})

        elif url.path == "/face":
            # {"make": true} gives the character its expressions (the mouth is looked for, or "mouth": five points in the
            # model's own axes, and "pins": {name: point}, more places put right by hand); {"mix": {expression: {part: [left, right]}}}
            # keeps how strong every part of the face moves; {"remove": true} takes them off
            params = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            body = os.path.join(job_dir(), "body")
            if not slot_state("body") or joined_part():
                self.send_json({"ok": False, "error": "Keep or undo the join first." if joined_part() else "Load the body first."})
                return
            if params.get("remove"):
                with lock:
                    for name in FACE_FILES:
                        if os.path.isfile(os.path.join(job_dir(), name)):
                            os.remove(os.path.join(job_dir(), name))
                    shutil.rmtree(os.path.join(job_dir(), "export"), ignore_errors=True)
                self.send_json({"ok": True, "face": {}})
                return
            if "look" in params:
                # {"look": {...}} keeps another shape of the teeth and the tongue (teeth.clean) and gives it back for the page;
                # {"look": "human"}: human teeth, every time a little different ones
                with lock:
                    path = os.path.join(job_dir(), "face.json")
                    state = read_json(path, {})
                    try:
                        if params["look"] == "human":
                            old = state.get("look") or {}
                            look = teeth.natural(int.from_bytes(os.urandom(3), "big"))
                            look["tongue"] = old.get("tongue") or {}
                            look["colours"].update({k: v for k, v in (old.get("colours") or {}).items() if k != "teeth"})
                        else:
                            look = teeth.clean(params["look"])
                        new = face_teeth(look) if state.get("made") else None
                    except (AttributeError, KeyError, IndexError, TypeError, ValueError):
                        new = None
                    if new is None:
                        self.send_json({"ok": False, "error": "The teeth could not be changed. Make the expressions again."})
                        return
                    if state.get("look") != look:
                        state["look"] = look
                        write_json(path, state)
                        shutil.rmtree(os.path.join(job_dir(), "export"), ignore_errors=True)
                self.send_json({"ok": True, "look": look, "teeth": new, "styles": teeth.STYLES, "usual": teeth.COLOURS,
                                "limits": {"all": teeth.ALL, "one": teeth.ONE, "tongue": teeth.TONGUE}})
                return
            if "mix" in params:
                try:
                    mix = {str(e)[:20]: {str(p)[:20]: [min(max(float(v), 0), 2) for v in two[:2]] for p, two in parts.items() if len(two) == 2} for e, parts in params["mix"].items()}
                except (AttributeError, TypeError, ValueError):
                    self.send_json({"ok": False, "error": "The strengths of the expressions are not numbers."})
                    return
                with lock:
                    state = read_json(os.path.join(job_dir(), "face.json"), {})
                    if state.get("made") and state.get("mix") != mix:
                        state["mix"] = mix
                        write_json(os.path.join(job_dir(), "face.json"), state)
                        shutil.rmtree(os.path.join(job_dir(), "export"), ignore_errors=True)
                self.send_json({"ok": True, "face": face_state()})
                return
            try:
                pins = {k: [float(v) for v in p[:3]] for k, p in (params.get("pins") or {}).items() if k in FACE_SPOTS}
                if any(len(p) != 3 for p in pins.values()):
                    raise ValueError
                mouth = {k: [float(v) for v in params["mouth"][k][:3]] for k in ("right", "left", "top", "bottom", "middle")} if params.get("mouth") else None
                if mouth and any(len(p) != 3 for p in mouth.values()):
                    raise ValueError
            except (AttributeError, KeyError, TypeError, ValueError):
                self.send_json({"ok": False, "error": "The points of the face are missing."})
                return
            work = [os.path.join(job_dir(), n) for n in ("face_eyes.json", "face_mouth.json", "face_pins.json", "face_new.glb", "face_new.npz")]
            with lock:
                progress["text"] = "Starting"
                state = blink_state()
                if state.get("eyes"):
                    write_json(work[0], state["eyes"])
                if mouth:
                    write_json(work[1], mouth)
                if pins:
                    write_json(work[2], pins)
                head = os.path.join(job_dir(), "blink_preview.glb")
                ok, result = run_blender("expression.py", [os.path.join(body, "model.glb"), os.path.join(body, "info.json"), work[0] if state.get("eyes") else "-",
                                                           work[1] if mouth else "-", work[2] if pins else "-", head if state.get("made") and not state.get("stale") and os.path.isfile(head) else "-"] + work[3:])
                if ok:
                    os.replace(work[3], os.path.join(job_dir(), "face_preview.glb"))
                    os.replace(work[4], os.path.join(job_dir(), "face_parts.npz"))
                    measure = os.path.join(job_dir(), "face_new_teeth.json")
                    if os.path.isfile(measure):
                        os.replace(measure, os.path.join(job_dir(), "face_teeth.json"))
                    elif os.path.isfile(os.path.join(job_dir(), "face_teeth.json")):
                        os.remove(os.path.join(job_dir(), "face_teeth.json"))
                    old = face_state()          # (a new character gets teeth of its own, never the same as the last one)
                    write_json(os.path.join(job_dir(), "face.json"), {"made": True, "version": FACE_MADE, "mix": old.get("mix") or {}, "look": old.get("look") or teeth.natural(
                        zlib.crc32(json.dumps([result["spots"], result["mouth"]]).encode())), **{
                        k: result[k] for k in ("mouth", "eyes", "found", "names", "opens", "spots", "pins", "recipe", "middle", "wide")}})
                    shutil.rmtree(os.path.join(job_dir(), "export"), ignore_errors=True)
                for name in work:
                    if os.path.isfile(name):
                        os.remove(name)
            self.send_json({"ok": True, "face": face_state()} if ok else {"ok": False, "error": result})

        elif url.path == "/cut":
            # {"slot", "point", "normal", "radius"}: the knife cuts a part and removes what lies past it (in the
            # model's own axes); {"slot", "undo": true} takes the last cut back
            params = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            slot = params.get("slot")
            info = slot_state(slot) if slot in CUT_SLOTS else None
            if not info or joined_part() or slot in kept_parts():
                self.send_json({"ok": False, "error": "Load this part first." if not info else
                                "Keep or undo the join first." if joined_part() else "This part is on the body already: cut the body instead."})
                return
            folder = os.path.join(job_dir(), slot)
            if params.get("undo"):
                with lock:
                    ok = undo_back("cut_" + slot)
                    if ok and slot == "body":
                        body_changed(face="head" in parts_cut(slot_state("body"), info))
                        then = read_json(os.path.join(folder, "kept_then.json"), None)
                        if then is not None:
                            kept_parts(lambda kept: then)       # the hand that was cut off is on again
                self.send_json({"ok": True, "info": slot_state(slot), "undo": undo_count("cut_" + slot)} if ok
                               else {"ok": False, "error": "There is nothing to undo."})
                return
            try:
                knife = {"point": [float(v) for v in params["point"][:3]], "normal": [float(v) for v in params["normal"][:3]],
                         "radius": float(params["radius"])}
            except (KeyError, TypeError, ValueError):
                self.send_json({"ok": False, "error": "The knife's place is missing."})
                return
            write_json(os.path.join(folder, "cut.json"), knife)
            with lock:
                progress["text"] = "Starting"
                ok, result = run_blender("cut.py", [os.path.join(folder, "model.glb"), os.path.join(folder, "cut.glb"),
                                                    os.path.join(folder, "cut.json")])
                if ok:
                    # the facts of the part (neck, wrist, arm ends) are found again on the new shape
                    cut = result
                    ok, result = run_blender("prepare.py", [os.path.join(folder, "cut.glb"), os.path.join(folder, "model_new.glb")])
                if ok:
                    if slot == "body":
                        write_json(os.path.join(folder, "kept_then.json"), kept_parts())
                    undo_keep("cut_" + slot)
                    os.replace(os.path.join(folder, "model_new.glb"), os.path.join(folder, "model.glb"))
                    result["name"] = info.get("name", slot)
                    write_json(os.path.join(folder, "info.json"), result)
                    if slot == "body":
                        gone = parts_cut(info, result)
                        body_changed(face="head" in gone)
                        kept_parts(lambda kept: [k for k in kept if k not in gone])     # its step is open again for a new one
                for name in ("cut.glb", "model_new.glb"):
                    if os.path.isfile(os.path.join(folder, name)):
                        os.remove(os.path.join(folder, name))
            self.send_json({"ok": True, "info": result, "cut": cut, "undo": undo_count("cut_" + slot)} if ok else {"ok": False, "error": result})

        elif url.path == "/library/use":
            # {"kind", "id"}: puts a library part in its slot, as if the user had dropped it (it is prepared already)
            params = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            kind = params.get("kind")
            source = library_item(kind, params.get("id"))
            if source is None:
                self.send_json({"ok": False, "error": "That part is not in the library."})
                return
            with lock:
                start_slot(kind)
                os.makedirs(os.path.join(job_dir(), kind), exist_ok=True)
                for name in ("model.glb", "info.json"):
                    shutil.copy(os.path.join(source, name), os.path.join(job_dir(), kind, name))
            self.send_json({"ok": True, "info": slot_state(kind)})

        elif url.path == "/prepare" and slot in SLOTS + ("clothes",):
            folder = os.path.join(job_dir(), slot, "in")
            files = os.listdir(folder) if os.path.isdir(folder) else []
            model = next((f for f in files if f.lower().endswith(MODEL_TYPES)), None)
            if model is None:
                self.send_json({"ok": False, "error": "No model file was given (GLB, FBX or OBJ)."})
                return
            with lock:
                progress["text"] = "Starting"
                ok, result = run_blender("prepare.py", [os.path.join(folder, model), os.path.join(job_dir(), slot, "model.glb")])
            if ok:
                result["name"] = model
                with open(os.path.join(job_dir(), slot, "info.json"), "w", encoding="utf-8") as f:
                    json.dump(result, f)
                self.send_json({"ok": True, "info": result})
            else:
                self.send_json({"ok": False, "error": result})

        elif url.path == "/join":
            params = json.loads(self.rfile.read(length).decode("utf-8"))
            part = params.get("part", "head")
            if part not in PARTS or not slot_state("body") or not slot_state(part):
                self.send_json({"ok": False, "error": "Load a body and this part first."})
                return
            kind = "head" if part == "head" else "hand"
            undo_clear("join")
            if isinstance(params.get("placing"), dict):
                # where and how big the part was put, so the other hand can be measured against it later
                placing = read_json(os.path.join(job_dir(), "placing.json"), {})
                placing[part] = params["placing"]
                write_json(os.path.join(job_dir(), "placing.json"), placing)
            out = os.path.join(job_dir(), "out")
            shutil.rmtree(out, ignore_errors=True)
            os.makedirs(out)
            with open(os.path.join(out, "params.json"), "w", encoding="utf-8") as f:
                json.dump({"matrix": [float(v) for v in params["matrix"]], "seam": float(params.get("seam", 0)),
                           "colour": bool(params.get("colour", True)), "kind": kind}, f)
            with lock:
                progress["text"] = "Starting"
                ok, result = run_blender("join.py", [os.path.join(job_dir(), "body", "model.glb"), os.path.join(job_dir(), part, "model.glb"),
                                                     os.path.join(out, "params.json"), out])
            if ok:
                with open(os.path.join(out, "part.json"), "w", encoding="utf-8") as f:
                    json.dump({"part": part}, f)
            self.send_json({"ok": True, "result": result, "folder": out} if ok else {"ok": False, "error": result})

        elif url.path == "/keep":
            # the joined model becomes the body, so the next part is joined onto it
            part, old = joined_part(), slot_state("body")
            if part is None or not old:
                self.send_json({"ok": False, "error": "Join a part first."})
                return
            fresh = os.path.join(job_dir(), "body", "model_new.glb")
            kept = []
            with lock:
                undo_clear("join")
                undo_clear("clothes")
                undo_clear("cut_body")
                progress["text"] = "Starting"
                ok, result = run_blender("prepare.py", [os.path.join(job_dir(), "out", "joined.glb"), fresh])
                if ok:
                    # only now is anything replaced: a failure above leaves the body and the join as they were
                    os.replace(fresh, os.path.join(job_dir(), "body", "model.glb"))
                    if part == "head":
                        blink_forget()
                    shutil.rmtree(os.path.join(job_dir(), "export"), ignore_errors=True)
                    if os.path.isfile(os.path.join(job_dir(), "body", "model_before_colour.glb")):
                        os.remove(os.path.join(job_dir(), "body", "model_before_colour.glb"))     # an older colour Undo would undo this join too
                    name = old.get("name", "body")
                    result["name"] = name if name.endswith(" + parts") else name + " + parts"
                    with open(os.path.join(job_dir(), "body", "info.json"), "w", encoding="utf-8") as f:
                        json.dump(result, f)
                    shutil.rmtree(os.path.join(job_dir(), "out"), ignore_errors=True)
                    shutil.rmtree(os.path.join(job_dir(), "skeleton"), ignore_errors=True)       # the body changed shape
                    kept = kept_parts(lambda kept: kept + [part] if part not in kept else kept)
            self.send_json({"ok": True, "info": result, "part": part, "kept": kept} if ok else {"ok": False, "error": result})

        elif url.path == "/skeleton":
            # {} finds the skeleton by itself; {"save": [{"name", "head"}, ...]} keeps joints the user moved;
            # {"advanced": true | false} adds or takes away the extra bones (built with the bendable model)
            params = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            folder = os.path.join(job_dir(), "skeleton")
            file = os.path.join(folder, "skeleton.json")
            if "advanced" in params and "save" not in params:
                data = read_json(file, None)
                if data is None:
                    self.send_json({"ok": False, "error": "Find the skeleton first."})
                    return
                data["advanced"] = bool(params["advanced"])
                with lock, open(file, "w", encoding="utf-8") as f:
                    json.dump(data, f)              # (newer than the bendable model: it is built again with the right bones)
                self.send_json({"ok": True, "advanced": data["advanced"]})
                return
            if "save" in params:
                data = read_json(file, None)
                if data is None:
                    self.send_json({"ok": False, "error": "Find the skeleton first."})
                    return
                moved = {j["name"]: [float(v) for v in j["head"][:3]] for j in params["save"]}
                for bone in data["bones"]:
                    if bone["name"] in moved:
                        bone["head"] = moved[bone["name"]]
                data["edited"] = True
                with lock, open(file, "w", encoding="utf-8") as f:
                    json.dump(data, f)
                self.send_json({"ok": True})
                return
            if not slot_state("body"):
                self.send_json({"ok": False, "error": "Load a body first."})
                return
            with lock:
                shutil.rmtree(folder, ignore_errors=True)       # the old joints, weights, pose and clothes go with it
                os.makedirs(folder)
                progress["text"] = "Starting"
                ok, result = run_blender("skeleton_find.py", [os.path.join(job_dir(), "body", "model.glb"), file])
                progress["text"] = ""
            self.send_json({"ok": True, "result": result} if ok else {"ok": False, "error": result})

        elif url.path == "/pose":
            # {} builds the model the page can bend; {"save": {bone: [x, y, z, w]}} keeps the pose the user made
            params = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            folder = os.path.join(job_dir(), "skeleton")
            if not slot_state("body") or not os.path.isfile(os.path.join(folder, "skeleton.json")):
                self.send_json({"ok": False, "error": "Find the skeleton first, in the Skeleton tab."})
                return
            if "save" in params:
                pose = {str(k): [float(x) for x in v[:4]] for k, v in params["save"].items()}
                with lock, open(os.path.join(folder, "pose.json"), "w", encoding="utf-8") as f:
                    json.dump(pose, f)
                self.send_json({"ok": True})
                return
            with lock:
                progress["text"] = "Starting"
                ok, result = build_pose()
            self.send_json({"ok": True, "result": result} if ok else {"ok": False, "error": result})

        elif url.path == "/fit":
            # {"mode": "place" | "fit", "matrix": [...], "tight": bool, "under": bool, "kind": "clothes" | "hair" | "hat" | "glasses" | "shoe" | "glove",
            #  "side": "l" | "r"} places or fits the clothes piece; {"top": name} puts a worn piece on top; {"remove": name} takes it off; {"off": true} takes all off
            params = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            folder = os.path.join(job_dir(), "skeleton")
            piece = os.path.join(job_dir(), "clothes", "model.glb")
            if params.get("undo"):
                # takes back the last cover made with the brush
                with lock:
                    ok = undo_back("clothes")
                self.send_json({"ok": True, "result": {"undo": undo_count("clothes")}} if ok else {"ok": False, "error": "There is nothing to undo."})
                return
            if params.get("cover") is None and params.get("mode") not in ("place", "pose"):
                undo_clear("clothes")                    # a new fit or a piece taken off: older covers can't be taken back
            if params.get("off"):
                with lock:
                    undress()
                self.send_json({"ok": True, "result": {"pieces": 0}})
                return
            if params.get("cover") is not None:
                # covers the spots the user painted where skin shows through the clothes
                if not clothed():
                    self.send_json({"ok": False, "error": "Fit a piece of clothing first."})
                    return
                points = [[float(v) for v in p[:4]] for p in params["cover"]][:5000]
                write_json(os.path.join(folder, "cover.json"), {"points": points})
                with lock:
                    progress["text"] = "Starting"
                    ok, result = run_blender("cover.py", [os.path.join(folder, "cover.json"), os.path.join(folder, "clothed_new.glb"),
                                                          os.path.join(folder, "clothed_new.blend")], blend=os.path.join(folder, "clothed.blend"))
                    if ok:
                        undo_keep("clothes")
                        for ext in (".glb", ".blend"):
                            os.replace(os.path.join(folder, "clothed_new" + ext), os.path.join(folder, "clothed" + ext))
                        result["undo"] = undo_count("clothes")
                self.send_json({"ok": True, "result": result} if ok else {"ok": False, "error": result})
                return
            if params.get("remove"):
                # takes off one piece ("last": the one that was put on last)
                name = params["remove"]
                if name != "last" and name not in [p["id"] for p in worn_list()]:
                    self.send_json({"ok": False, "error": "This piece is not on the character any more."})
                    return
                if clothed() <= 1:
                    with lock:
                        undress()
                    self.send_json({"ok": True, "result": {"pieces": 0}})
                    return
                with lock:
                    progress["text"] = "Starting"
                    ok, result = run_blender("clothes_remove.py", [os.path.join(folder, "clothed_new.glb"), os.path.join(folder, "clothed_new.blend"), name],
                                             blend=os.path.join(folder, "clothed.blend"))
                    if ok:
                        for ext in (".glb", ".blend"):
                            os.replace(os.path.join(folder, "clothed_new" + ext), os.path.join(folder, "clothed" + ext))
                        write_json(os.path.join(folder, "clothed.json"), {"pieces": result["pieces"], "list": result["list"]})
                self.send_json({"ok": True, "result": result} if ok else {"ok": False, "error": result})
                return
            if params.get("top"):
                # puts one of the worn pieces over the others
                if params["top"] not in [p["id"] for p in worn_list()]:
                    self.send_json({"ok": False, "error": "This piece is not on the character any more."})
                    return
                with lock:
                    progress["text"] = "Starting"
                    ok, result = run_blender("layers.py", [params["top"], os.path.join(folder, "clothed_new.glb"), os.path.join(folder, "clothed_new.blend")],
                                             blend=os.path.join(folder, "clothed.blend"))
                    if ok:
                        for ext in (".glb", ".blend"):
                            os.replace(os.path.join(folder, "clothed_new" + ext), os.path.join(folder, "clothed" + ext))
                        write_json(os.path.join(folder, "clothed.json"), {"pieces": result["pieces"], "list": result["list"]})
                self.send_json({"ok": True, "result": result} if ok else {"ok": False, "error": result})
                return
            if not os.path.isfile(os.path.join(folder, "skeleton.json")) or not os.path.isfile(piece):
                self.send_json({"ok": False, "error": "Find the skeleton and drop a piece of clothing first."})
                return
            mode = params.get("mode") if params.get("mode") in ("place", "pose") else "fit"
            with lock:
                progress["text"] = "Starting"
                ok, result = True, None
                if pose_state() != "ready" or not os.path.isfile(os.path.join(folder, "posed.blend")):
                    ok, result = build_pose()
                if ok:
                    kind = params.get("kind") if params.get("kind") in ("hair", "hat", "glasses", "shoe", "glove") else "clothes"
                    side = "r" if params.get("side") == "r" else "l"
                    title = str(slot_state("clothes").get("name", ""))[:60]
                    if kind != "clothes":
                        title += " (%s)" % ({"l": "left ", "r": "right "}[side] + kind if kind in ("shoe", "glove") else kind)
                    with open(os.path.join(folder, "fit_params.json"), "w", encoding="utf-8") as f:
                        json.dump({"mode": mode, "matrix": [float(v) for v in params["matrix"]], "tight": params.get("tight") is True, "under": params.get("under") is True,
                                   "kind": kind, "side": side, "title": title}, f)
                    base = os.path.join(folder, "clothed.blend" if clothed() else "posed.blend")
                    ok, result = run_blender("fit.py", [os.path.join(folder, "posed.npz"), os.path.join(folder, "pose.json"), piece,
                                                        os.path.join(folder, "fit_params.json"), os.path.join(folder, "clothed_new.glb"),
                                                        os.path.join(folder, "clothed_new.blend")], blend=base)
                    if ok and mode == "fit":
                        for ext in (".glb", ".blend"):
                            os.replace(os.path.join(folder, "clothed_new" + ext), os.path.join(folder, "clothed" + ext))
                        with open(os.path.join(folder, "clothed.json"), "w", encoding="utf-8") as f:
                            json.dump({"pieces": result["pieces"], "list": result["list"]}, f)
            self.send_json({"ok": True, "result": result} if ok else {"ok": False, "error": result})

        elif url.path == "/colour":
            # one skin for the whole character: {} looks, {"match": part} makes every skin like that part's,
            # {"target": [r, g, b]} (with or without match) gives it that colour, {"undo": true} goes back
            params = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            body = os.path.join(job_dir(), "body", "model.glb")
            backup = os.path.join(job_dir(), "body", "model_before_colour.glb")
            if not slot_state("body"):
                self.send_json({"ok": False, "error": "Load a body first."})
                return
            if params.get("undo"):
                with lock:
                    if os.path.isfile(backup):
                        os.replace(backup, body)
                        colour_changed()
                self.send_json({"ok": True, "result": {}, "undo": False})
                return
            work = os.path.join(job_dir(), "body", "colour.json")
            fresh = os.path.join(job_dir(), "body", "model_new.glb")
            target, match = params.get("target"), params.get("match")
            job = {}
            if target:
                job["target"] = [float(v) for v in target[:3]]
            if isinstance(match, str) and match:
                job["match"] = match[:80]
            with open(work, "w", encoding="utf-8") as f:
                json.dump(job, f)
            with lock:
                progress["text"] = "Starting"
                ok, result = run_blender("colour.py", [body, work] + ([fresh] if job else []))
                if ok and job:
                    # the model as it was stays beside it, for Undo
                    shutil.copyfile(body, backup)
                    os.replace(fresh, body)
                    colour_changed()
            self.send_json({"ok": True, "result": result, "undo": os.path.isfile(backup)} if ok else {"ok": False, "error": result})

        elif url.path == "/smooth":
            # one more smoothing pass over the finished join (can be asked for again and again)
            out = os.path.join(job_dir(), "out")
            if not os.path.isfile(os.path.join(out, "joined.glb")) or not os.path.isfile(os.path.join(out, "join_info.json")):
                self.send_json({"ok": False, "error": "Join a part onto the body first."})
                return
            with lock:
                progress["text"] = "Starting"
                copy = undo_keep("join")
                ok, result = run_blender("smooth.py", [out])
                if ok:
                    result["undo"] = undo_count("join")
                else:
                    undo_back("join")                     # a job that failed half way leaves nothing behind
            self.send_json({"ok": True, "result": result} if ok else {"ok": False, "error": result})

        elif url.path == "/undo":
            # takes back the last smoothing or melt of the join being checked
            with lock:
                ok = undo_back("join")
            self.send_json({"ok": True, "result": {"undo": undo_count("join")}} if ok else {"ok": False, "error": "There is nothing to undo."})

        elif url.path == "/melt":
            # melts the area the user painted with the brush on the finished join
            params = json.loads(self.rfile.read(length).decode("utf-8"))
            out = os.path.join(job_dir(), "out")
            if not os.path.isfile(os.path.join(out, "joined.glb")):
                self.send_json({"ok": False, "error": "Join a part onto the body first."})
                return
            points = [[float(v) for v in p[:4]] for p in params.get("points", [])][:5000]
            with lock:
                progress["text"] = "Starting"
                undo_keep("join")
                with open(os.path.join(out, "melt.json"), "w", encoding="utf-8") as f:
                    json.dump({"points": points}, f)
                ok, result = run_blender("melt.py", [out])
                if ok:
                    result["undo"] = undo_count("join")
                else:
                    undo_back("join")
            self.send_json({"ok": True, "result": result} if ok else {"ok": False, "error": result})
        else:
            self.send_error(404)


if __name__ == "__main__":
    args = sys.argv[1:]

    def option(name, default):
        return args[args.index(name) + 1] if name in args and args.index(name) + 1 < len(args) else default

    PORT = int(option("--port", os.environ.get("STUDIO_PORT", PORT)))
    LOCAL_JOB = os.path.abspath(option("--job", LOCAL_JOB))      # another project folder
    LIBRARY = os.path.abspath(option("--library", os.environ.get("STUDIO_LIBRARY", LIBRARY)))
    if args[:1] == ["library"]:
        plain = [a for i, a in enumerate(args[2:]) if not a.startswith("--") and args[2:][i - 1:i] not in (["--name"], ["--library"])]
        if args[1:2] == ["add"] and len(plain) >= 2:
            problem = library_add(plain[0], plain[1:], option("--name", ""))
        elif args[1:2] == ["remove"] and len(plain) == 2 and library_item(*plain):
            shutil.rmtree(library_item(*plain))
            library_tidy()
            problem = print("Removed.")
        elif args[1:2] == ["light"]:
            for kind, items in library_list().items():
                for i in items:
                    started = time.time()
                    library_light(kind, i["id"])
                    print("{:11} {:30} {:.0f} s".format(kind, i["id"], time.time() - started), flush=True)
            problem = library_tidy()
        elif args[1:2] == ["list"]:
            problem = print("\n".join("{:11} {:30} {}".format(k, i["id"], i["name"]) for k, items in library_list().items() for i in items) or "The library is empty.")
        else:
            problem = "Use: library add <kind> <model file> [pictures...] [--name \"Name\"]  |  library list  |  library light  |  library remove <kind> <id>"
        if problem:
            print(problem)
        sys.exit(1 if problem else 0)
    os.makedirs(LOCAL_JOB, exist_ok=True)
    if "--open" in args and open_page():
        sys.exit(0)
    print("Moonlit Studio: http://localhost:{}   (Ctrl+C to stop)".format(PORT), flush=True)
    if blender_exe() is None:
        print("WARNING: Blender was not found. Set BLENDER_EXE to the Blender program.", flush=True)
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
