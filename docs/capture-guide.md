> **Superseded (decision 021):** capture is now one phone from behind, the SwingVision spot.
> This two-phone guide is kept for the validation setup only.

# Filming guide: the one recording session

One outing, about 40 minutes on court, that gives everything the MVP needs from you: a test
of the pipeline on real video, serves to build the twin, serves it never sees (to test it),
and a second setup the same day (to test that the advice is stable). Right-handed server
assumed; for a left-hander, mirror "right" and "left".

## Before you go

- [ ] Two phones that film slow motion at **240 fps, 1080p**. iPhone: Settings > Camera >
      Record Slo-mo > 1080p at 240 fps.
- [ ] **At least 15 GB free** on each phone (slow motion is about 350 MB a minute).
- [ ] Both phones charged.
- [ ] Two tripods, or anything steady at chest height (a bag on a bench works).
- [ ] Daylight, ideally not straight into either camera.
- [ ] Tennis balls, and the racket you normally serve with.
- [ ] Optional but valuable: bright tape (white or neon) on the racket tip, on both sides of
      the head and on the throat. It lets the software see the racket's angle.
- [ ] Optional but valuable: a way to measure serve speed. A radar gun, or SwingVision on a
      third phone behind you. This is the only check of the twin's ball speed.
- [ ] Write down: your **height (cm)**, **weight (kg)**, **racket length** (27 in if
      standard), and that you serve **right-handed**.

## Where the phones go

Use the court lines, no measuring needed:

- **Front phone:** on the service line at the centre T, facing you, slightly to your left
  so the ball does not fly at it.
- **Side phone:** on the doubles sideline, level with where you serve from, facing you
  (your racket side).
- Both **upright (portrait)**, at chest height.

Check each screen: your whole body fits with room to spare, feet at the bottom and the racket
at full reach above your head at the top, including the jump. Closer is better than farther,
as long as nothing is cut off.

## Phone settings

- Slow motion, 240 fps, 1080p.
- Tap and hold on your body until **AE/AF lock** shows, so brightness and focus stay fixed.
- Stabilisation or "action mode" off.
- Once set, do not touch, zoom or move a phone during a block.

## The session: two blocks of 10 serves

Serve from the **deuce side**. Hit the **same serve every time**: your normal first serve,
same type and same target. Mixing serve types makes the twin and the stability test
unreliable. Otherwise serve as you normally would; nothing about your technique should change
for the camera.

**Block A**

1. Start both phones recording. Walk to your spot.
2. **Clap once, loudly.** This lines the two videos up in time.
3. **Stand still for 3 seconds**, facing the front phone, arms out to the sides. This
   measures your body.
4. **10 serves** at your normal pace, with a normal pause between them. A miss is fine; keep
   going.
5. **Clap once more.** Stop both phones.

**Reset (this is the stability test)**

6. Pick both phones up and set them down again in roughly the same places, as if it were a
   new session. Lock focus and exposure again.

**Block B**

7. Repeat steps 1 to 5: clap, stand still, 10 serves, clap, stop.

If a radar gun or SwingVision is running, note each serve's speed in order (a voice memo
works).

## Before you leave the court

- [ ] Play back the start of each video on each phone: you can hear the clap and see your
      whole body, including the racket at full reach.
- [ ] Four videos in total: front and side for block A, front and side for block B.

## Sending the videos

Send the original files, not through messaging apps (they compress the video and can drop
slow motion to normal speed; the software checks it got about 240 frames a second). AirDrop
or a cable to the laptop is best. Put them in:

```
data/sessions/<date>/front_A.mov
                     side_A.mov
                     front_B.mov
                     side_B.mov
                     player.txt        height_cm, weight_kg, racket_in, hand
                     speeds.txt        optional: one speed per serve, in order
```

`data/` stays on the laptop and is never uploaded to GitHub.

## What the 20 serves are used for

| Use | Serves |
| --- | --- |
| Test the pipeline on real video | All |
| Build your twin (body, strength, settings) | 8 from block A |
| Test the twin on serves it never saw | the other 2 from block A |
| Stability: same top change from an independent setup | block B against block A |
| Ball speed check | every serve, if speeds were recorded |

## What happens next

The software reads both videos, lines them up on the clap and the ball impacts, finds your
joints, works out where the phones were from your body, builds your serve in 3D, then builds
and tests your twin. Expect rough edges on the first run; this session is designed so that
fixing them does not need a second visit to the court.
