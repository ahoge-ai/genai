# Quickstart: Validating the Image Generation Host with SD1.5 txt2img

## Prerequisites

- Node + pnpm; `pnpm install` at repo root.
- Desktop Chrome/Edge with WebNN enabled (`chrome://flags/#web-machine-learning-neural-network`)
  and the File System Access API. For SC-010, a second device (or backend) without float16.
- On disk: an empty folder to use as the app directory, and elsewhere: an SD1.5 single-file
  checkpoint (e.g. `v1-5-pruned-emaonly.safetensors`), a second SD1.5 fine-tune, two UNet-only
  `.safetensors`, a standalone VAE (e.g. `vae-ft-mse-840000-ema-pruned.safetensors`), an SD1.5
  diffusers folder, and an SDXL or unrelated `.safetensors`.
- Network access to huggingface.co for scenarios that download default sources.

## Automated checks

```bash
pnpm typecheck
```

```bash
pnpm --filter @ahoge/genai test
```

```bash
pnpm --filter @ahoge/genai test:browser
```

Expected: all pass, including protocol round-trip tests (SC-008); browser tests report "skipped"
when WebNN is unavailable.

## Manual scenarios

```bash
pnpm dev
```

| # | Scenario | Steps | Expected | Covers |
|---|----------|-------|----------|--------|
| 0 | App directory | Open UI with no app directory chosen | Only "Choose app directory" available; after choosing the empty folder it contains `models/` and `downloads/models/` | US1 AS1 |
| 1 | No WebNN | Open UI without WebNN | Host description says generation unavailable, with reason | US6, SC-013 |
| 1b | Missing op | Import the fixture with the device's op support stubbed to omit an op the fixture uses (`?stubMissingOp=<op>` dev flag) | Compatibility names the missing op; loading refuses before any tensor data read | US6 AS2, SC-013 |
| 2 | Fixture | Import `tests/fixtures/test-pattern.safetensors` → add → load → generate | Identified as *Test pattern*; form shows extra *Pattern* field; 64×64 image | US5, SC-006 |
| 3 | Multiple matches | Import the fixture with both fixture pipelines registered | Asked to choose between the two pipelines | US4 AS1 |
| 4 | Import SD1.5 | Import the base checkpoint | *Stable Diffusion 1.5*; text encoder / UNet / VAE located in the file; asked to download the tokenizer from `openai/clip-vit-large-patch14`; compatible precisions listed; file not copied | US1 AS2 |
| 5 | Tokenizer download | Confirm the request from #4 | It listed `vocab.json`, `merges.txt` and total size; files appear in `downloads/models/openai/clip-vit-large-patch14/`; import finishes complete | US1 AS3 |
| 6 | Add + load | Name, add, then Load | `models/<id>.json` written (plain JSON, relative locations); entry listed with txt2img; load progress per component with precision; ready | US1 AS4–5, SC-014 |
| 7 | Generate | Prompt "a red fox in snow, photo", seed 42, defaults | Progress encode → denoise 1–25 → decode; coherent 512×512; Save works | US1 AS6–7, SC-002 |
| 8 | Determinism | Repeat #7 | Pixel-identical | SC-003 |
| 9 | Schedulers | Repeat #7 with each scheduler (labels + descriptions in dropdown) | Image each time, no reload | US1 AS9, SC-009 |
| 10 | Sizes | Generate at 512×768 and 768×512 | `rebuild` stage, then images; no file prompts | US1 AS9, SC-011 |
| 11 | Validation | Steps 0, width 500, or empty prompt | Inline error; no generation | US1 AS10 |
| 12 | Fine-tune | Import, add, load the fine-tune; repeat #7 | SD1.5, complete without any request (tokenizer from app downloads); visibly different image | US1 AS11, SC-004 |
| 13 | Incomplete | Import the first UNet-only file | SD1.5; asked to download text encoder + VAE from `stable-diffusion-v1-5/stable-diffusion-v1-5` (exact files and size listed) | US2 AS1 |
| 14 | Download | Confirm #13 | Progress; files under `downloads/models/stable-diffusion-v1-5/stable-diffusion-v1-5/`; complete; add → load → generate | US2 AS2 |
| 15 | Reuse | Import the second UNet-only file | Complete with no request | US2 AS5, SC-005 |
| 16 | Decline | Delete the downloaded SD repo folder, import a UNet-only file, decline the download; pick a matching VAE file, then decline the text encoder pick; try Add | Asked for each component's file; VAE located; text encoder missing; Add refused listing it | US2 AS3–4 |
| 17 | Diffusers | Import the diffusers folder | SD1.5 from `model_index.json` + `unet/config.json`; all components including tokenizer located in the folder | US2 AS6 |
| 18 | Replace VAE | On the result of #4 (or #17), Replace VAE → pick the standalone VAE; then pick the UNet-only file instead | Standalone VAE located and used in the configuration; UNet-only file reported as mismatch | US2 AS7 |
| 19 | No match | Import the SDXL/unrelated file, and a folder without `model_index.json` | Import fails with the reason (`no-match` / `no-reader`) | US4 AS2 |
| 20 | Persistence | Reload page | Asked to re-grant the app directory once; models listed; load asks for access to the imported file if needed; generates | US3 AS1–2, SC-012 |
| 21 | Same file | Import the base checkpoint again | Same import id in the new result's locations; existing model stays available | US3 AS4 |
| 22 | Moved files | Rename an imported model file, reload | Entry "missing files", file named; removable (config file deleted, model file untouched) | US3 AS3 |
| 23 | Cancel | Cancel during download, load, generation; cancel an import with a pending request | No partial file / available / loaded; request disappears | Edge cases |
| 24 | Network | DevTools Network throughout #4–#15 | Zero requests during #6–#12 and #15; requests only during #4–#5 and #13–#14 (size lookup for the confirmation, download after confirming) | SC-007 |
| 25 | Precision | #4–#7 on a device without float16 | float32 compute + conversions shown; generates | SC-010 |

Record time from #0 to the first image (excluding download time) against SC-001 (under 5 minutes).
