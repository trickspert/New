# 🌍 GeoFinder: find where any photo was taken

Drop in a photo (a street, a beach, **mountains, a forest, mostly sky**) and GeoFinder shows on a map where it
was most likely taken, how sure it is, and the other places it could be.

It works in two stages:

1. **Exact:** if the file still has **GPS in its EXIF metadata** (photos straight from a phone or camera),
   you get the exact spot, plus camera model and capture time.
2. **AI estimate:** otherwise it uses **[GeoCLIP](https://github.com/VicenteVivan/geo-clip)** (NeurIPS 2023,
   trained on 4.7 million geotagged Flickr photos from all over the world). It compares the image against
   100,000 locations on Earth, then:
   - re-weights them with a **country second opinion** from [StreetCLIP](https://huggingface.co/geolocal/StreetCLIP)
     (a CLIP model further trained to recognise countries). On the benchmark this raised the right-country
     rate from ~44% to ~51%;
   - groups the guesses into **regions** with a confidence and a ± km radius;
   - names the place offline (GeoNames), or with a full address from OpenStreetMap if you tick that box;
   - draws everything on an interactive map (streets + satellite) with a heatmap of the model's belief.

## How accurate is it, honestly?

Measured on 820 photos with a known location (full numbers in [Accuracy](#accuracy)):

- **Everyday roadside photos from random places:** right country **~54%** of the time, within 750 km ~49%,
  within 200 km ~16%, within 25 km ~2%.
- **Photos showing only trees, hills and sky** (the road cropped away): right country only **~13%**, typical error
  thousands of km. There is very little location information in such pixels, and no public model fixes that.
- **Exact GPS** whenever the file still has its metadata: that is the only way to get metre-level accuracy.

Famous places and distinctive scenery (landmarks, coastlines, well-known mountains) do much better than random
roadsides; GeoCLIP's paper reports ~35% within 25 km on the Im2GPS3k Flickr benchmark, which is full of those.
Things in a photo that help: roads, signs, road markings, buildings, vegetation type, soil colour, distinctive
mountain shapes, coastline. Each result comes with a confidence label that says how far off similar guesses
were on the benchmark.

## Install

You need **Python 3.11, 3.12 or 3.13** (3.13 recommended) and ~8 GB free disk space
(PyTorch + two 1.7 GB models). It uses ~4.5 GB of RAM, so 8 GB or more is recommended. A GPU is optional; on a normal CPU each photo takes
a couple of seconds once the models are loaded (loading takes ~20-30 s at start-up).

> **Why the original GeoCLIP probably didn't install for you:** the current `geoclip` package (1.3) requires
> **Python ≥ 3.11 and Pillow 13**. On Python 3.10 or older, pip fails or picks an old version that breaks with
> current `transformers`. On Windows, a plain `pip install torch` may also pull the wrong build. The installers
> below handle all of this.

### Windows

1. Install Python 3.13 from <https://www.python.org/downloads/> and **tick "Add python.exe to PATH"**.
2. Download this repo (green **Code** button → **Download ZIP**, then unzip) or `git clone` it.
3. Double-click **`install.bat`** (one time, ~5-15 minutes; it downloads PyTorch and the two AI models).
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
python -m geofinder.download           # pre-fetch the models (~3.4 GB)
python -m geofinder.app
```

## Android app (offline)

A native Android app (Android 9+, 64-bit) with **both AI models inside the APK**: it locates photos
**without internet and without uploading anything**. Internet is only used for map tiles and the optional
address lookup.

**Install:** on your phone, open the repo's
[**Releases → android-latest**](https://github.com/trickspert/New/releases/tag/android-latest) page, download
`GeoFinder.apk` (~800 MB) and open it; allow "install unknown apps" for your browser when asked.

**Use:** tap *Choose a photo*, or *Share* a photo to GeoFinder from your gallery or camera. You get the same answer
as the desktop app: exact GPS if the file has it, otherwise the AI estimate with confidence, map (streets/satellite),
heatmap and top 5 regions, plus buttons for Google Maps / Google Earth.

- First start takes ~10-30 s while the models load; each photo then takes a few seconds (phone dependent).
- Allow *"access your media location"* when asked, or Android hides the GPS data of gallery photos from apps.
- The APK is signed with a development key (fine for sideloading; not set up for the Play Store).

**How it is built** (all in `.github/workflows/android.yml`, runs on every push):
1. `scripts/export_mobile.py` converts GeoCLIP's and StreetCLIP's image models to ONNX with 8-bit weight-only
   quantization (embeddings stay within cosine 0.999 of the full model; plain dynamic int8 only reached 0.97 because
   of CLIP's activation outliers), and writes the 100K-location gallery, country prompts and an offline city table.
2. `android/core` is the pipeline in plain Kotlin (preprocessing = exact port of Pillow's bicubic resampler,
   scoring, StreetCLIP fusion, clustering, place names). Its unit tests run the real ONNX models and check the
   results against the Python reference.
3. `android/app` wraps it: ONNX Runtime (models memory-mapped from the APK), photo picker / share target, EXIF,
   and a Leaflet map UI.

Measured on 200 held-out photos, the phone pipeline is as accurate as the desktop app (see
`docs/benchmarks/mobile_vs_desktop.txt`).

Build it yourself: run `python scripts/export_mobile.py`, then `cd android && ./gradlew :app:assembleRelease`
(needs the Android SDK, e.g. from Android Studio).

## Use

**Web app:** `run.bat` / `./run.sh` (or `python -m geofinder.app`). Upload a photo and it locates it immediately.

- *Use GPS from photo metadata*: untick to test what the AI alone would say.
- *Country second opinion (StreetCLIP)*: on by default because it measurably helps (see [Accuracy](#accuracy)).
  Its licence is CC BY-NC 4.0 (**non-commercial use only**). Untick it, or start with `--no-streetclip`, to skip it.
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
python -m geofinder photo.jpg --online --no-exif   # full address; ignore GPS in the file
python -m geofinder photo.jpg --no-streetclip      # GeoCLIP only (faster, less accurate)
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

gf = GeoFinder()                      # GeoFinder(use_country_prior=False) to skip StreetCLIP
r = gf.locate("photo.jpg")
print(r.source, r.lat, r.lon, r.radius_km, r.confidence, r.place["label"])
for region in r.regions:
    print(region.confidence, region.place["label"])
```

## Accuracy

Test data: the **OpenStreetView-5M** test split (street-level photos from 144 countries, true GPS known), shard 0
(1,000 photos). 300 of them were used to choose the defaults; the table below is on the **other 700**, which played
no part in any choice. "Nature only" is 120 of those photos cropped to their top 45% (trees, hillsides, sky),
with the road, signs and cars cut away. CPU, December 2026, geoclip 1.3.0.

| Photos | Method | <25 km | <200 km | <750 km | <2500 km | median error | right country |
|---|---|---|---|---|---|---|---|
| 700 held-out | GeoCLIP alone (its own `predict()`) | 2.0% | 14.3% | 45.7% | 75.1% | 849 km | 47.6% |
| 700 held-out | **GeoFinder default (GeoCLIP + StreetCLIP)** | **2.1%** | **16.1%** | **48.9%** | **79.6%** | **777 km** | **54.0%** |
| 120 nature only | GeoCLIP alone | 0.8% | 2.5% | 9.2% | 31.7% | 6378 km | 13.3% |
| 120 nature only | GeoFinder default | 0.8% | 1.7% | 10.8% | 31.7% | 7280 km | 13.3% |

**Tried and dropped** (measured on the 300 tuning photos, no improvement): averaging several crops of the photo
(both edges plus the letterboxed full frame), the probability-weighted centre of the best region, and a
fine-grained pin search using GeoCLIP's continuous location encoder. They are still in the code
(`GeoFinder(multi_view=True, refine=True)`, `evaluate.py --ablation`) if you want to experiment.

**What the confidence means** (default mode, 700 held-out photos):

| confidence | photos | within 200 km | within 750 km | median error |
|---|---|---|---|---|
| under 20% | 85 | 5% | 31% | 1691 km |
| 20-80% | 568 | 16% | 51% | ~700 km |
| 80% and up | 47 | 43% | 62% | 287 km |

With the country second opinion switched off, the raw number is better calibrated: at 80%+, 12 of 15 guesses
were within 200 km (median 84 km); under 20%, median error was 1774 km.

Keep in mind: this benchmark is street-level imagery from rural and suburban roads, which is harder than typical
holiday photos, and 700 photos give roughly ±4 percentage points of uncertainty on each figure.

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
| `install.bat` closes instantly / "py is not recognized" | Reinstall Python from python.org with *Add python.exe to PATH* and the *py launcher* ticked. |
| `Python 3.11, 3.12 or 3.13 was not found` | Install Python 3.13 from python.org, tick *Add to PATH*, rerun `install.bat`. |
| Download of the model fails / very slow | Check internet; the model comes from huggingface.co. Rerun `python -m geofinder.download`. |
| `No space left on device` | Free ~8 GB. Models live in `%USERPROFILE%\.cache\huggingface`; set `HF_HOME` to move them. |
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
scripts/evaluate.py       accuracy benchmark
scripts/export_mobile.py  models + data for the Android app
android/core/             phone pipeline in Kotlin (+ parity tests)
android/app/              Android app (ONNX Runtime + WebView/Leaflet UI)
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
