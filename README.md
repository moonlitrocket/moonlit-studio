# Moonlit Studio

Join, rig and dress 3D characters on your own computer.

Bring a body, a head, two hands and clothes as separate 3D models, and leave with one character that is ready to animate. It opens in your browser, but everything runs on your computer: no account, and your models are not sent anywhere.

![A finished character in Moonlit Studio](docs/dressed.jpg)

## What it does

1. **Join the parts.** Put a head or a hand roughly in place and press Join. The seam is closed and looks like one model.
2. **Match the skin.** One skin colour for the whole character.
3. **Add a blink.** The studio finds the eyes and draws a line on each lid. You can move every point.
4. **Find the skeleton.** One press finds 60 joints, fingers included.
5. **Change the pose.** Click a joint and turn it.
6. **Fit the clothes.** Drop a shirt or trousers, and the studio fits them so they move with the body.
7. **Download** the character as GLB or FBX, for Unreal Engine, Blender and other tools.

There is also a knife to cut a part, a brush to melt a seam or cover a spot, undo, and a choice of how detailed the view is.

| Joining a head | The blink | The skeleton |
| --- | --- | --- |
| ![Join](docs/join.jpg) | ![Blink](docs/blink.jpg) | ![Skeleton](docs/skeleton.jpg) |

## Get your computer ready

1. **Install [Blender 5.0.1](https://download.blender.org/release/Blender5.0/blender-5.0.1-windows-x64.msi)** (free). It does the model work in the background; you never open it. Newer versions are not tested yet.
2. **Download this project:** press **Code > Download ZIP** on this page. Right-click the ZIP and choose **Extract All**.
3. **Double-click `Moonlit Studio.bat`.** The studio opens in your browser. Keep the small black window open while you work.

Windows may ask first, because the file comes from the internet.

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

Any Python 3.10 or newer can run it: `python studio.py`, then open http://localhost:8770. If Blender is not in its usual folder, set `BLENDER_EXE` to the full path of the program first.

## Models

No models come with the code. Use your own GLB, FBX or OBJ files, up to 400 MB each.

To pick your models with one click, put them in your own library:

```
python studio.py library add head "path/to/head.glb" --name "My head"
```

(This one needs Python installed.)

The kinds are `body`, `head`, `hand_left`, `hand_right` and `clothes`.

## Support the project

The tool is free. If it saves you time, you can [support it here](https://www.moonlitrocket.com/studio#support).

Found a problem? Open an issue, and say which step you were on and what the message said.
