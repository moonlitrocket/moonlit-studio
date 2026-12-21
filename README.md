# Moonlit Studio

Join, rig and dress 3D characters on your own computer.

Bring a body, a head, two hands and clothes as separate 3D models, and leave with one character that is ready to animate. It opens in your browser, but everything runs on your computer: no account, and your models are not sent anywhere.

![A finished character in Moonlit Studio](docs/dressed.jpg)

## What it does

1. **Join the parts.** Put a head or a hand roughly in place and press Join. The seam is closed and looks like one model.
2. **Match the skin.** The body, the head and the hands get the same skin: the same colour, light and shade, and shine. Pick the part the others copy, or your own colour.
3. **Add a blink.** The studio finds the eyes and draws a line on each lid. You can move every point. The character gets round eyes that can look around.
4. **Make expressions.** Smile, big smile, sad, angry, surprised, open mouth, tongue and winks. You set how strong every part of the face moves, and the shape of the teeth. For a cartoon or animal-like face, drag the points to the right places first. A guide with pictures shows where each point goes.
5. **Find the skeleton.** One press finds 60 joints, fingers included, and a guide with pictures shows where each one belongs. The advanced skeleton (on by default) adds a root, five spine bones, a second neck bone and twist bones in the arms and legs, named like Unreal's own: 80 bones.
6. **Change the pose.** Pick a ready pose (T pose, A pose, sitting, running and more), or click a joint and turn it.
7. **Fit the clothes.** Drop a shirt or trousers, and the studio fits them so they move with the body. Choose Tight or Normal, wear several pieces, and pick which one is on top. Hair, hats, glasses, shoes and gloves each fit their own way: hair sits on the head by itself, hats and glasses stay hard and move with the head, shoes go on the left or right foot with bending toes, over or under the trousers, and gloves go on one hand with bending fingers.
8. **Download** the character as GLB or FBX, for Unreal Engine, Blender and other tools. The expressions and the blink are in the file as morph targets. The skin under the clothes can be left out. Or download the body and the clothes as two files with the same skeleton.

There is also a knife to cut a part, a brush to melt a seam or cover a spot, undo, and a choice of how detailed the view is.

| Joining a head | The blink | Expressions |
| --- | --- | --- |
| ![Join](docs/join.jpg) | ![Blink](docs/blink.jpg) | ![Expressions](docs/expressions.jpg) |

| The skeleton | Ready poses |
| --- | --- |
| ![Skeleton](docs/skeleton.jpg) | ![Poses](docs/pose.jpg) |

## Get your computer ready

1. **Install [Blender 5.0.1](https://download.blender.org/release/Blender5.0/blender-5.0.1-windows-x64.msi)** (free). It does the model work in the background; you never open it. Newer versions are not tested yet.
2. **Download this project:** press **Code > Download ZIP** on this page. Right-click the ZIP and choose **Extract All**.
3. **Double-click `Moonlit Studio.bat`.** The studio opens in your browser. Keep the small black window open while you work.

Windows may ask first, because the file comes from the internet.

**Is Blender ready?** Click the Blender sign at the bottom left of the studio. Green: it was found and it works. Orange: it works, but it is not the tested version. Red: it was not found, and the box tells you what to do. If Blender is in an unusual folder, paste its path there.

| | |
| --- | --- |
| **Computer** | Windows 10 or 11 (64-bit), with a mouse. Mac and Linux are not tested yet. |
| **Memory** | 16 GB. With 8 GB, use models up to about 300,000 triangles. For the Full view of very detailed models, 32 GB. |
| **Graphics** | A card with 4 GB or more is best. The Full view needs 8 GB. |
| **Disk** | 10 GB free. A very detailed character can take several GB while you work. |
| **Browser** | An up-to-date Chrome or Edge |
| **Internet** | Needed when the studio opens (the page loads three.js). Your models are not sent anywhere. |

To work well: close games and other big programs, and pick the **Light** view if the picture is slow. Your downloads keep the full detail.

### Without the start file

Any Python 3.10 or newer can run it: `python studio.py`, then open http://localhost:8770. If Blender is not in its usual folder, paste its path in the Blender box at the bottom left, or set `BLENDER_EXE` to the full path of the program first.

## Models

No models come with the code. Use your own GLB, FBX or OBJ files, up to 400 MB each.

To pick your models with one click, put them in your own library:

```
python studio.py library add head "path/to/head.glb" --name "My head"
```

(This one needs Python installed.)

The kinds are `body`, `head`, `hand_left`, `hand_right` and `clothes`.

## Made with

- [Blender](https://www.blender.org) does the model work. It is a program by the Blender Foundation and is not part of this project. The Blender logo belongs to the Blender Foundation, which does not endorse this tool.
- [three.js](https://threejs.org) and [three-mesh-bvh](https://github.com/gkjohnson/three-mesh-bvh) (MIT) show the models in the browser.
- The expressions and the inside of the mouth come from [GNM](https://github.com/google/GNM), Copyright 2026 Google LLC, under the Apache License 2.0. See `blender/gnm_face.txt` and `blender/gnm_license.txt`.

## Support the project

The tool is free. If it saves you time, you can [support it here](https://www.moonlitrocket.com/studio#support).

Found a problem? Open an issue, and say which step you were on and what the message said.
