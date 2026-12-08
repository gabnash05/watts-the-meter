# Watt’s the Meter? showcase

Run from the project root:

```powershell
.\showcase\start.ps1
```

Open http://127.0.0.1:8765. For a phone on the same trusted Wi-Fi, run:

```powershell
.\showcase\start.ps1 -Bind 0.0.0.0
```

Open the laptop’s LAN address on port 8765. On phones, **Take photo** opens the device’s capture picker and **Upload photo** opens the gallery. This works on a plain LAN URL. Desktop live camera preview needs localhost or HTTPS. The server accepts JPEG, PNG, and WebP photos up to 20 MiB.

## Use the showcase

1. Take or upload a meter photo. **Review reading** opens with the original photo ready to edit. Drag the box, a corner, or an edge. Pinch or Ctrl+scroll to zoom and drag outside the box to pan. Keyboard users can focus a handle and use the arrows (Shift moves ten pixels). Releasing a changed crop starts a reread after 500 ms. **Refresh reading** retries immediately. Compare the last read crop with the digit wheels, use their upper and lower buttons to correct a digit, and slide the decimal into place. **Type reading** supports direct entry. A new suggestion after a manual correction requires your choice.
2. **Save reading** to a house or save it unlinked. Add a first house using the **Save to** selector.
3. **Bill forecast** tracks each house and utility separately. Save a scan, or use **Add reading** to enter a dated meter value from an earlier bill. One dated reading gives one chart point. **Billing settings** sets a recurring monthly closing day and an optional unit rate. With two different reading dates the tracker can estimate usage over the next full billing cycle and multiply it by the rate for the estimated charge. Use **Previous records** to check and correct entries. Unlinked scans can be assigned to a house here.

Readings and cycle details are stored in this browser for this origin. Phones and laptops have separate records. The Python server keeps recent uploads in memory for crop and utility changes.

## Development

- The React screens and shared TypeScript components are in src/. Visual tokens and controls come from mobile/design/Watts-The-Meter-Design-System.zip.
- Run npm ci and npm run build inside showcase/ to check types and build dist/. The Python server serves that bundle and the API from one origin. For frontend development, run npm run dev while the Python server listens on port 8765.
- **Settings** lists available checkpoints and Dryad test photos. The v3 workflow uses the electricity detector with PARSeq-Tiny and loads the water detector when first requested. Models remain resident between requests. Crop refresh uses original-resolution pixels and skips detection.
- Requires Node.js 20.19+ or 22.12+, the project’s Windows Python environments, and local model artifacts.


## Photo transport

File uploads keep a browser object URL for immediate preview and request `/api/read?preview=local`. The service retains the original for crop edits using the returned photo ID. Samples continue to receive server previews.

To benchmark two smaller requests on a phone, open the showcase with `?upload=split` before the hash. The browser sends a detector JPEG with a maximum edge of 1,600 pixels to `/api/detect` and a full-detail PNG crop to `/api/recognize`. A manual crop sends only the PNG. Browser encoding failures fall back to the full upload. The default remains a single upload pending measurements on the demo phone.

Inspect `Server-Timing` on each POST and `meter-selection-to-review` in browser Performance entries. The latter includes two animation frames after switching to review.

### Measured on the demo laptop

Headless Chrome used a 390 by 844 touch viewport, the GTX 1650 Ti detector and the CPU PARSeq reader. The table measures file selection through review rendering for three YUVA validation photos (72,312, 775,104 and 1,235,448 bytes), repeated three times per transport and network condition. The simulated link used 5 Mbps upload, 10 Mbps download and 40 ms latency. These desktop measurements include browser image processing. The nearest-rank p95 is the slowest of nine reads in each row.

| Connection | Transport | Median | p95 |
| --- | --- | ---: | ---: |
| Loopback | Original file | 293 ms | 573 ms |
| Loopback | Detector frame + crop | 340 ms | 458 ms |
| Simulated link | Original file | 1,552 ms | 2,341 ms |
| Simulated link | Detector frame + crop | 1,509 ms | 1,643 ms |

On the simulated link, splitting the largest file reduced upload bytes from 1,235,448 to 685,080 and median review time from 2,326 to 1,509 ms. Splitting the smallest file increased upload bytes from 72,312 to 434,903 and median time from 351 to 1,028 ms. The lossless register crop can exceed the original compressed file. A physical phone and Wi-Fi trial is still needed to choose an automatic threshold.

Both transports returned identical strings on the same 26 labeled electricity validation photos, with 23 exact reads. Median browser crop/frame encoding time was 70 ms across those split runs. On one electricity photo, suppressing the redundant original preview reduced the response body from 144,697 to 57,317 bytes. On one water sample it fell from 55,195 to 4,045 bytes.

Model startup took 23.5 s. The first request using the water detector took 4.85 s. Four subsequent localhost requests on the same water image had a median of 83 ms, versus 263 ms on the large electricity image. Six cached crop requests per utility had medians of 51 ms for water and 180 ms for electricity. These request timings exclude browser rendering. The water sample measures latency only.
