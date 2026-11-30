Edge Impulse public project 683243 - 'testing' dataset
Source: https://studio.edgeimpulse.com/public/683243/live/acquisition/testing
Project: AI project Waste Classification (owner: jeloows)
Downloaded: 2026-11-29

Total samples: 560
Images downloaded: 560
Label files: 560
Metadata files: 560
Failed downloads: 0

Layout:
  images/             - original JPEG images (640x640, RGB)
  labels/             - YOLO-format .txt files (one per image, normalized cx cy w h)
  metadata/           - full per-sample JSON from Edge Impulse (includes raw bboxes,
                        sha256, timestamps, sensors, etc.)
  samples_listing.json - the full raw listing response from the Edge Impulse API
  classes.txt         - class id -> label name (line N = class id N)
  README.txt          - this file

Classes (4):
  0 = metal
  1 = organic
  2 = paper
  3 = plastic

Note: This is the 'testing' split only. The project also has 'training' and 'anomaly' splits
which can be fetched by changing the 'category' query parameter in the API.
