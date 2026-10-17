# Filming guide: first two-phone test

A short first recording so the pipeline can run on real video for the first time. About
20 minutes on court. Right-handed server assumed; for a left-hander, mirror "right" and "left".

## You need

- Two phones that can film slow motion at 240 frames per second, 1080p.
- Two tripods or anything steady at about chest height (a bag on a bench works). The phones
  must not move during a recording.
- Daylight, ideally not straight into either camera.
- Optional: bright tape (white or neon) on the racket tip, both sides of the head, and the
  throat. It helps the software see the racket's angle.
- Optional: a tape measure.

## Where the phones go

Stand where you serve from. Then:

- **Front phone:** about 5 m in front of you, facing back at you, slightly to your left so the
  ball does not fly at it. Inside the court near the service line is about right.
- **Side phone:** about 5 m to your right (your racket side), level with you, facing you.

Both phones in **portrait** (upright), at chest height. Check on each screen that your whole
body fits with room to spare: feet at the bottom, and the racket at full reach above your head
at the top, including any jump. Fill as much of the frame as that allows; closer is better
than farther, as long as nothing gets cut off.

If you have a tape measure, note each phone's distance to your serving spot and its height.

## Phone settings

- Slow motion, **240 fps, 1080p**.
- Tap and hold on your body until the screen shows **AE/AF lock**, so brightness and focus
  stay fixed.
- Turn off any stabilisation or "action mode" if the phone has it.
- Once set, do not touch, zoom or move the phones until you are done.

## What to record

1. **Court clip, 10 seconds:** both phones recording, nobody in frame, so the court lines are
   visible. This is for working out where the phones are.
2. **Serves:** start both phones recording, walk to your spot, **clap once, loudly**, then
   serve 5 times at your normal pace. Stop both phones. The clap and the ball impacts line the
   two videos up in time.
3. If you can, repeat step 2 for 5 more serves.

Serve as you normally would. Nothing about your technique should change for the camera.

## Sending the videos

Send the original files, not through messaging apps (they compress the video). AirDrop or a
cable to the laptop is best. Put them in:

```
data/sessions/<date>/front_court.mov   front_serves.mov
                     side_court.mov    side_serves.mov
```

`data/` stays on the laptop and is never uploaded to GitHub.

## What happens next

The software finds your joints in every frame of both videos, works out where the phones
were, lines the two videos up, and builds your serve in 3D. The first run is a test of the
pipeline on real footage; expect rough edges.
