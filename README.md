# 🌍 GeoFinder: find where any photo was taken

Drop in a photo (a street, a beach, **mountains, a forest, mostly sky**) and GeoFinder shows on a map where it
was most likely taken, how sure it is, and the other places it could be.

It works in two stages:

1. **Exact:** if the file still has **GPS in its EXIF metadata** (photos straight from a phone or camera),
   you get the exact spot, plus camera model and capture time.
2. **AI estimate:** otherwise it uses **[GeoCLIP](https://github.com/VicenteVivan/geo-clip)** (NeurIPS 2023,
   trained on 4.7 million geotagged Flickr photos from all over the world). It compares the image against
   100,000 locations on Earth, then:
   - looks at **several crops** of the photo (both edges of wide shots, and the whole frame), not just the centre;
   - groups the guesses into **regions** with a confidence and a ± km radius;
   - **refines the pin** with a fine search, because the model can score *any* coordinate, not only its 100K grid;
   - optional **country second opinion** from [StreetCLIP](https://huggingface.co/geolocal/StreetCLIP);
   - names the place offline (GeoNames), or with a full address from OpenStreetMap if you tick that box.

## How accurate is it, honestly?

Measured on photos with a known location (see [Accuracy](#accuracy) for the numbers and how to rerun it).
In short, **the country or region is usually right; the city sometimes; the exact street rarely.**
No public model can pinpoint a random photo of trees or sky to the metre, because there isn't enough
information in the pixels. Things that help a lot: roads, signs, road markings, buildings, vegetation type,
soil colour, mountains with a distinctive shape, coastline, landmarks.

The confidence number is meaningful: high-confidence answers are far more often right (table below),
so treat anything under ~30% as a hint and check the other regions on the map.

## Install

You need **Python 3.11, 3.12 or 3.13** (3.13 recommended) and ~6 GB free disk space
(PyTorch + the 1.7 GB model). A GPU is optional; on a normal CPU each photo takes a few seconds.

> **Why the original GeoCLIP probably didn't install for you:** the current `geoclip` package (1.3) requires
> **Python ≥ 3.11 and Pillow 13**. On Python 3.10 or older, pip fails or picks an old version that breaks with
> current `transformers`. On Windows, a plain `pip install torch` may also pull the wrong build. The installers
> below handle all of this.

### Windows

1. Install Python 3.13 from <https://www.python.org/downloads/> and **tick "Add python.exe to PATH"**.
2. Download this repo (green **Code** button → **Download ZIP**, then unzip) or `git clone` it.
3. Double-click **`install.bat`** (one time, ~5-15 minutes; it downloads PyTorch and the AI model).
4. Double-click **`run.bat`**. Your browser opens at <http://127.0.0.1:7860>.

### macOS / Linux

```bash
git clone https://github.com/trickspert/New.git geofinder && cd geofinder
./install.sh
./run.sh
```

### By hand (any OS)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install torch torchvision          # or the right command from pytorch.org for your GPU
pip install -r requirements.txt
python -m geofinder.download           # pre-fetch the model (~1.7 GB)
python -m geofinder.app
```

## Use

**Web app:** `run.bat` / `./run.sh` (or `python -m geofinder.app`). Upload a photo and it locates it immediately.

- *Use GPS from photo metadata*: untick to test what the AI alone would say.
- *Country second opinion (StreetCLIP)*: adds a second model (one-time 1.7 GB download). See the accuracy
  table for when it helps. Its licence is CC BY-NC 4.0 (**non-commercial only**).
- *Look up full address online*: uses OpenStreetMap Nominatim (needs internet, max 1 lookup/second).
- The map has **Streets / Satellite** layers, a heatmap of everywhere the model considered, circles for each
  region, and links to Google Maps / Google Earth 3D for checking the terrain yourself.
- `run.bat --share` gives a temporary public link so you can use it from your phone.

**Command line:**

```bash
python -m geofinder photo.jpg                     # one photo
python -m geofinder C:\Users\me\Pictures\trip     # a whole folder
python -m geofinder photo.jpg --map maps          # also save an interactive map (maps/photo_map.html)
python -m geofinder photo.jpg --json              # machine-readable output
python -m geofinder photo.jpg --streetclip --online --no-exif
```

Example output:

```
=== no_gps.jpg
    BEST GUESS: 22.78662, 91.50482  (±80 km, confidence 12%)
    ~26 km from Chhagalnaiya, Chittagong, Bangladesh
    https://www.google.com/maps?q=22.786620,91.504823
    other possibilities:
      #2  9.8%    23.2794,   89.6419  ±147 km  ~20 km from Narail, Khulna, Bangladesh
      #3  7.7%    10.6908,  106.1000  ±82 km  near Thanh Hoa, Long An, Vietnam
```

(The true location of that photo was Netrakona, Bangladesh: right country, ~250 km off.)

**From Python:**

```python
from geofinder import GeoFinder

gf = GeoFinder()                      # GeoFinder(use_country_prior=True) for StreetCLIP
r = gf.locate("photo.jpg")
print(r.source, r.lat, r.lon, r.radius_km, r.confidence, r.place["label"])
for region in r.regions:
    print(region.confidence, region.place["label"])
```

## Accuracy

ACCURACY_TABLE

Reproduce or test on your own photos with known locations (a CSV with `path,lat,lon`):

```bash
python scripts/evaluate.py --csv my_photos.csv --streetclip
```

## Tips for better results

- Use the **original file** from the phone/camera. WhatsApp, Instagram, Facebook and screenshots remove GPS data.
- Uncropped, wide photos with the horizon and ground work better than close-ups.
- Several photos from the same trip? Run them all (point the CLI at the folder) and look where they agree.
- Check the top 2-3 regions in Satellite view or Google Earth 3D: compare mountain shapes, vegetation and roads.

## Troubleshooting

| Problem | Fix |
|---|---|
| `Python 3.11, 3.12 or 3.13 was not found` | Install Python 3.13 from python.org, tick *Add to PATH*, rerun `install.bat`. |
| Download of the model fails / very slow | Check internet; the model comes from huggingface.co. Rerun `python -m geofinder.download`. |
| `No space left on device` | Free ~6 GB. Models live in `%USERPROFILE%\.cache\huggingface`; set `HF_HOME` to move them. |
| Map is blank | The map tiles load from the internet (OpenStreetMap / Esri); check your connection. |
| HEIC photos from iPhone | Supported via `pillow-heif` (installed automatically). |
| Out of memory on GPU | `run.bat --device cpu` |

## Project layout

```
geofinder/
  exif.py      GPS / camera / date from EXIF (also HEIC)
  model.py     GeoCLIP wrapper: multi-view embedding, cached gallery, pin refinement
  country.py   optional StreetCLIP country classifier
  geo.py       distances, spherical means, clustering (pure numpy, unit-tested)
  places.py    offline (GeoNames) and online (OpenStreetMap) place names
  pipeline.py  photo -> LocateResult
  mapview.py   interactive Leaflet map
  app.py       web app (Gradio)
  cli.py       command line
  download.py  pre-fetch model weights
scripts/evaluate.py   accuracy benchmark
tests/                unit tests (python -m pytest)
```

## Credits and licences

- GeoCLIP: Vivanco, Nayak, Shah, *GeoCLIP: Clip-Inspired Alignment between Locations and Images for Effective
  Worldwide Geo-localization*, NeurIPS 2023. Code and weights MIT.
- CLIP ViT-L/14 by OpenAI. StreetCLIP by Haas et al. (PIGEON authors), CC BY-NC 4.0.
- Place names: GeoNames (CC BY 4.0) via `reverse_geocoder`; OpenStreetMap Nominatim (ODbL).
- Benchmark images: OpenStreetView-5M test split (CC BY-SA 4.0).

Please use this for your own photos, travel memories, games like GeoGuessr-style practice, research and
verification work. Don't use it to track down people.
