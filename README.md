# Trackmania AI

These are the two AIs from my [YouTube videos](https://www.youtube.com/@Retryk1). They only know one track, A03-Race. The Part 1 AI's best lap is 18.68 and the Part 2 AI's best lap is 18.18.

## If you post it, credit me

You can use this AI, change it and train your own with it. But if you post a video, clip or stream with it, you have to credit me. Put this in the description:

> AI by Retryk: https://www.youtube.com/@Retryk1

Don't post it as your own AI.

## Install

You need a Windows PC.

1. Install [Python](https://www.python.org/ftp/python/3.12.10/python-3.12.10-amd64.exe). Tick "Add python.exe to PATH" before you click Install Now. (This picture is from an older version, so the words are slightly different.)

   <img src="pictures/step_python.png" width="480" alt="Tick the PATH box, then click Install Now">

2. Install [TrackMania Nations Forever](https://store.steampowered.com/app/11020/TrackMania_Nations_Forever/) (free on Steam). Open it once and make a profile.
3. Do this [Steam fix](https://steamcommunity.com/sharedfiles/filedetails/?id=448953593), or the next step won't work.
4. Install [TMInterface 1.4.3](https://donadigo.com/files/TMInterface/TMInterface_1.4.3_Setup.exe). Newer versions don't work with this.
5. On this page, click the green Code button, then Download ZIP.

   <img src="pictures/step_download.png" width="400" alt="The green Code button and Download ZIP">

6. Open the ZIP and click Extract all.

   <img src="pictures/step_extract.png" width="560" alt="The Extract all button">

## Watch it drive

1. Open TMInterface from the Start menu. It opens the game.
2. Start A03-Race.
3. In the folder you extracted, double-click "Watch Part 1 AI" or "Watch Part 2 AI".

   <img src="pictures/step_watch.png" width="480" alt="The two Watch files">

4. Type a speed and how many laps, or just press Enter twice.
5. Go back to the game and don't touch the keys.

It isn't a replay. The AI looks at the car's speed, direction and wheels and the road ahead, then picks which keys to hold. Part 1 does that 20 times a second and Part 2 does it 100 times a second.

## Speed

When you're watching, 1 is normal, 2 is twice as fast and 0.5 is slow motion. The lap time doesn't change. Don't go over 5.

When you're training, use the speed buttons on the control panel:

- 1x: normal speed, for watching
- 10x and 25x: for slower PCs
- 40x: use this one
- 50x: can mess up if your PC is busy
- 75x: fastest, but the lap times stop being reliable

## Train your own

You need an NVIDIA graphics card and about 10 GB of free space.

1. Open the game with TMInterface and start A03-Race.
2. Double-click "Train Your Own AI". The first time downloads about 3 GB.
3. Click 40x on the control panel and leave it running. Mine took about 8 minutes to finish its first lap.
4. Close the control panel to save. Open it again to keep going.

To see the control panel and graph without the game, double-click "Try the Graph Without the Game". It uses a pretend car, so the graph might stay empty.

### Control panel

![Control panel](pictures/control_panel.png)

- Attempts: how many times it has tried
- Best time: its fastest lap
- Farthest: how far it has made it down the track
- Pause: stops and starts training
- Watch best run: plays its fastest lap at normal speed
- Save now: saves without closing
- Arrows: the keys it's pressing

### Graph

![Graph](pictures/graph.png)

This is my whole 48 hours of training. Each dot is a finished lap, and lower is faster. The white line is the best time so far, and a dot with a white ring is a new best. The dotted lines are the times to beat. Put your mouse on a dot to see its time. After 4,000 laps, dots get averaged together so you can still read it.

- Orange: driving its best
- Blue: trying random things
- Green: riding the edge
- Yellow: letting off the gas
- Pink: crazy moves
- Light blue: brute force
- Purple: parts of different laps joined together

Yours will only have orange, blue, green and pink.

## Problems

- "Python is missing": install Python again and tick "Add python.exe to PATH".
- "Waiting for the game": open the game with TMInterface, not Steam.
- "No race is running": start A03-Race.
- It keeps crashing: make sure you're on A03-Race.

## Credits

[donadigo](https://donadigo.com) made TMInterface. Yosh's Trackmania AI videos gave me the idea. oli10 has the real world record, 18.23. These laps are tool-made and don't count, so don't upload them as your own.

[GPL-3.0 license](LICENSE)
