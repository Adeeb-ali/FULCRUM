# Night Vision run

Mode: **PYNQ-Z2: Fulcrum FPGA + TinyChat FPGA**. 24 photo(s).

| photo | objects | brighten | clean | detect | describe | total |
|---|---|---:|---:|---:|---:|---:|
| Bicycle_2015_00483.jpg | three bicycles on the left | 6.35 s | 6.28 s | 13.80 s | 8.4 s, 12.4 tok/s | 37.2 s |
| Bicycle_2015_00643.jpg | a bicycle on the left | 6.45 s | 6.39 s | 12.47 s | 6.6 s, 12.6 tok/s | 34.3 s |
| Boat_2015_01130.jpg | a boat on the left | 6.47 s | 6.47 s | 13.40 s | 7.4 s, 12.3 tok/s | 36.2 s |
| Boat_2015_01255.jpg | a boat in the middle | 6.06 s | 6.10 s | 12.70 s | 8.4 s, 12.1 tok/s | 35.5 s |
| Bottle_2015_01744.jpg | a bottle on the right, a person on the left and a traffic light in the middle | 5.99 s | 6.11 s | 12.76 s | 8.0 s, 12.5 tok/s | 35.2 s |
| Bottle_2015_01750.jpg | none | 7.24 s | 7.23 s | 13.76 s | 8.2 s, 12.4 tok/s | 38.6 s |
| Bus_2015_02347.jpg | none | 2.11 s | 1.92 s | 12.79 s | 8.2 s, 12.3 tok/s | 27.1 s |
| Bus_2015_02384.jpg | a bus in the middle | 7.37 s | 7.07 s | 13.04 s | 8.4 s, 12.2 tok/s | 38.0 s |
| Car_2015_02830.jpg | a car on the right | 7.59 s | 7.13 s | 13.08 s | 7.7 s, 12.4 tok/s | 37.9 s |
| Car_2015_02899.jpg | two cars across the picture | 7.48 s | 7.22 s | 13.06 s | 8.0 s, 12.2 tok/s | 38.2 s |
| Cat_2015_03471.jpg | a cat in the middle | 7.09 s | 6.83 s | 13.24 s | 8.4 s, 12.1 tok/s | 37.7 s |
| Cat_2015_03740.png | none | 5.52 s | 5.08 s | 13.03 s | 8.3 s, 12.3 tok/s | 34.0 s |
| Chair_2015_04306.jpg | a chair in the middle | 7.48 s | 7.18 s | 13.08 s | 6.1 s, 12.2 tok/s | 36.0 s |
| Chair_2015_04409.png | none | 3.96 s | 3.77 s | 13.16 s | 8.3 s, 12.3 tok/s | 31.3 s |
| Cup_2015_04829.jpg | five people across the picture, a dining table in the middle and a chair on the left | 6.19 s | 6.19 s | 13.06 s | 9.5 s, 12.1 tok/s | 37.4 s |
| Cup_2015_04852.JPEG | a wine glass in the middle | 6.24 s | 6.11 s | 13.05 s | 6.0 s, 12.7 tok/s | 33.6 s |
| Dog_2015_05388.jpg | none | 7.55 s | 7.32 s | 13.15 s | 8.2 s, 12.3 tok/s | 38.3 s |
| Dog_2015_05566.jpg | a dog in the middle and a person on the left | 7.54 s | 7.16 s | 13.09 s | 8.9 s, 12.1 tok/s | 39.0 s |
| Motorbike_2015_06153.JPEG | three motorcycles across the picture and two bicycles across the picture | 7.58 s | 7.17 s | 13.29 s | 6.0 s, 12.7 tok/s | 36.2 s |
| Motorbike_2015_06198.png | a car on the left and a person on the left | 4.14 s | 3.62 s | 13.08 s | 6.0 s, 12.4 tok/s | 29.1 s |
| People_2015_06669.JPEG | two people across the picture | 7.57 s | 7.08 s | 13.21 s | 8.4 s, 12.2 tok/s | 38.5 s |
| People_2015_06707.jpg | a person in the middle | 7.66 s | 7.06 s | 13.10 s | 6.4 s, 12.4 tok/s | 36.4 s |
| Table_2015_07306.png | none | 7.91 s | 7.56 s | 13.14 s | 8.2 s, 12.3 tok/s | 38.9 s |
| Table_2015_07322.png | two people across the picture | 5.52 s | 4.89 s | 13.09 s | 8.4 s, 12.1 tok/s | 34.0 s |

FPGA result == ARM-only numpy result, bit for bit (photo 1): **True**

Same photo on the ARM CPU only: brighten 8.5 s, clean 20.3 s, detect 16.8 s.

FPGA overlay switch: Fulcrum -> TinyChat 0.42 s, TinyChat -> Fulcrum 0.33 s.

## What the AI wrote

**Bicycle_2015_00483.jpg** (objects: three bicycles on the left)

- describe: As the sun sets, the three bicycles on the left are a stark contrast to the warm glow of the city skyline. The bicycles are a mix of sleek, high-performance vehicles and vintage, vintage-inspired contraptions, with a few modern, sleek models on the right.
- faithful: In this night, I can see three bicycles on the left.

**Bicycle_2015_00643.jpg** (objects: a bicycle on the left)

- describe: As the sun sets, a lone bicycle drifts lazily along the winding road, its tires creaking softly in the breeze. The rider, a young woman with a bright smile, is lost in thought, her eyes fixed on the horizon, as the bicycle's wheels scrape the wet pavement.
- faithful: In this night, I can see a bicycle on the left.

**Boat_2015_01130.jpg** (objects: a boat on the left)

- describe: As the boat slips smoothly into the darkness, the stars begin to twinkle like diamonds in the sky, casting an ethereal glow over the deserted island. The boat's hull creaks softly, and the sound of the waves gently lapping against the shore fills the air, creating a soothing melody that lulls the crew to sleep.
- faithful: In this night, I can see a boat on the left.

**Boat_2015_01255.jpg** (objects: a boat in the middle)

- describe: As the boat slips beneath the waves, the stars begin to twinkle like diamonds in the darkening sky, casting an ethereal glow over the scene. The boat, a sturdy vessel, is gliding smoothly through the water, its sails billowing behind it like a ghostly cloak.
- faithful: In this night, I can see a boat in the middle.

**Bottle_2015_01744.jpg** (objects: a bottle on the right, a person on the left and a traffic light in the middle)

- describe: As the night air fills the small café, a lone figure stands at the edge of the bar, sipping a cold coffee and staring out the window at the cityscape below. The traffic light is a stark contrast to the peaceful atmosphere, with a single car speeding by, its headlights illuminating the darkening sky.
- faithful: In this night, I can see a bottle on the right, a person on the left, and a traffic light in the middle.

**Bottle_2015_01750.jpg** (objects: none)

- describe: In a dimly lit alleyway, a lone figure stands frozen, their eyes fixed on the darkness, as if lost in thought. The air is heavy with the scent of smoke and decay, and the only sound is the faint whisper of a faint wind.
- faithful: In this night, I can see nothing clear.

**Bus_2015_02347.jpg** (objects: none)

- describe: In a dimly lit alleyway, a lone figure stands frozen, their eyes fixed on the darkness, as if lost in thought. The air is heavy with the scent of smoke and decay, and the only sound is the faint whisper of a faint wind.
- faithful: In this night, I can see nothing clear.

**Bus_2015_02384.jpg** (objects: a bus in the middle)

- describe: As the bus drifts through the night, the stars twinkle like diamonds in the dark sky, casting an ethereal glow over the deserted streets. The bus's windows are bathed in a soft, golden light, and the air is heavy with the scent of smoke and ozone.
- faithful: In this night, a bus is seen in the middle.

**Car_2015_02830.jpg** (objects: a car on the right)

- describe: As the car pulls into the parking lot, the driver's eyes adjust to the dim light, and the driver's gaze falls upon the stars twinkling above. The car's hood swings open, revealing a sleek black sedan with a sleek black roof, and the driver's eyes lock onto the stars, a reminder of the vast expanse of space beyond the horizon.
- faithful: In this night, I can see a car on the right.

**Car_2015_02899.jpg** (objects: two cars across the picture)

- describe: As the two cars zip across the city, the sky is painted with hues of orange and pink, and the stars twinkle like diamonds in the darkening sky. The two cars, each with a different color, are racing against time, their engines roaring to life as they zip across the city, their chrome and paintwork a testament to their speed and determination.
- faithful: In this night, I can see two cars across the picture.

**Cat_2015_03471.jpg** (objects: a cat in the middle)

- describe: As the moon rises over the city, a cat stirs in the middle of the night, its fur ruffled by the gentle breeze. The cat's eyes, a deep brown, seem to hold a world of mystery, as if it's waiting for something to happen.
- faithful: In this night, I can see a cat in the middle.

**Cat_2015_03740.png** (objects: none)

- describe: In a dimly lit alleyway, a lone figure stands frozen, their eyes fixed on the darkness, as if lost in thought. The air is heavy with the scent of smoke and decay, and the only sound is the faint whisper of a faint wind.
- faithful: In this night, I can see nothing clear.

**Chair_2015_04306.jpg** (objects: a chair in the middle)

- describe: As the sun sets, a lone figure sits in a chair, their eyes fixed on the stars above, their gaze lost in thought. The air is heavy with the scent of smoke and incense, and the only sound is the soft hum of the night air.
- faithful: In this night, I can see a chair in the middle.

**Chair_2015_04409.png** (objects: none)

- describe: In a dimly lit alleyway, a lone figure stands frozen, their eyes fixed on the darkness, as if lost in thought. The air is heavy with the scent of smoke and decay, and the only sound is the faint whisper of a faint wind.
- faithful: In this night, I can see nothing clear.

**Cup_2015_04829.jpg** (objects: five people across the picture, a dining table in the middle and a chair on the left)

- describe: In a dimly lit, dimly lit, dimly lit, dimly lit, dimly lit, dimly lit, dimly lit, dimly lit, dimly lit, dimly lit, dimly lit, dimly lit, dimly lit, dimly lit, dimly lit, dimly lit, dimly lit, dimly lit, dimly lit, dimly
- faithful: In this night photo, I can see five people across the picture, a dining table in the middle, and a chair on the left.

**Cup_2015_04852.JPEG** (objects: a wine glass in the middle)

- describe: In the dimly lit evening, a lone wine glass sits atop a small wooden table, its surface adorned with a few bottles of fine vintages. The atmosphere is one of quiet contemplation, as the stars begin to twinkle in the night sky.
- faithful: In this night, I can see a wine glass in the middle.

**Dog_2015_05388.jpg** (objects: none)

- describe: In a dimly lit alleyway, a lone figure stands frozen, their eyes fixed on the darkness, as if lost in thought. The air is heavy with the scent of smoke and decay, and the only sound is the faint whisper of a faint wind.
- faithful: In this night, I can see nothing clear.

**Dog_2015_05566.jpg** (objects: a dog in the middle and a person on the left)

- describe: As the sun dipped below the horizon, casting a warm glow over the sleepy town, a lone dog named Max sat on the porch, his ears perked up, his tail wagging wildly. The air was filled with the sweet scent of blooming flowers, and the sound of crickets provided a soothing background melody.
- faithful: In this night, I can see a dog and a person on the left.

**Motorbike_2015_06153.JPEG** (objects: three motorcycles across the picture and two bicycles across the picture)

- describe: In a dark, stormy night, three motorcycles glide across the picture, their motorcycles swerving wildly as they speed through the darkness, their bicycles weaving in and out of the shadows, creating a mesmerizing display of light and shadow.
- faithful: In this night, I can see three motorcycles and two bicycles across the picture.

**Motorbike_2015_06198.png** (objects: a car on the left and a person on the left)

- describe: As the car pulls into the parking lot, the driver's eyes scan the road, taking in the vibrant colors of the city, and the person on the left, a young woman, looks up, her eyes sparkling with excitement.
- faithful: In this night, I can see a car on the left and a person on the left.

**People_2015_06669.JPEG** (objects: two people across the picture)

- describe: As the sun sets, the two people in the picture are both asleep, their faces a stark contrast to the warm glow of the setting sun. They are both in a deep, dark room, their eyes closed, and their bodies are frozen in a state of deep sleep.
- faithful: In this night, I can see two people across the picture.

**People_2015_06707.jpg** (objects: a person in the middle)

- describe: As the night air clings to the person's skin, a warm glow emanates from the room, casting a golden light on their face. The person's eyes, though still closed, seem to hold a deep sadness, as if the weight of their past is slowly lifting.
- faithful: In this night, I can see a person in the middle.

**Table_2015_07306.png** (objects: none)

- describe: In a dimly lit alleyway, a lone figure stands frozen, their eyes fixed on the darkness, as if lost in thought. The air is heavy with the scent of smoke and decay, and the only sound is the faint whisper of a faint wind.
- faithful: In this night, I can see nothing clear.

**Table_2015_07322.png** (objects: two people across the picture)

- describe: As the sun sets, the two people in the picture are both asleep, their faces a stark contrast to the warm glow of the setting sun. They are both in a deep, dark room, their eyes closed, and their bodies are frozen in a state of deep sleep.
- faithful: In this night, I can see two people across the picture.

