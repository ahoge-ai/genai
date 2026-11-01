# Quickstart: Validating the Image Generation Host with SD1.5 txt2img

## Prerequisites

- Node + pnpm; `pnpm install` at repo root.
- Desktop Chrome/Edge with WebNN enabled (`chrome://flags/#web-machine-learning-neural-network`)
  and the File System Access API. For SC-010, a second device (or backend) without float16.
- On disk: an SD1.5 single-file checkpoint (e.g. `v1-5-pruned-emaonly.safetensors`), a second
  SD1.5 fine-tune, a UNet-only `.safetensors`, an SDXL or unrelated `.safetensors`, and an empty
  folder for downloads.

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
| 1 | No WebNN | Open UI without WebNN | Host description says generation unavailable, with reason | US6, SC-013 |
| 1b | Missing op | Discover the fixture with the device's op support stubbed to omit an op the fixture uses (`?stubMissingOp=<op>` dev flag) | Compatibility names the missing op; loading refuses before any tensor data read | US6 AS2, SC-013 |
| 2 | Fixture | Add model → pick `tests/fixtures/test-pattern.safetensors` → add → load → generate | Identified as *Test pattern*; form shows extra *Pattern* field; 64×64 image | US5, SC-006 |
| 3 | Multiple matches | Discover the fixture file with both fixture pipelines registered | Two matches; UI asks which | US4 AS1 |
| 4 | Discover SD1.5 | Add model → pick base checkpoint | One match, *Stable Diffusion 1.5*, three component nodes "located", compatible precisions listed | US1 AS1 |
| 5 | Add + load | Add, then Load | Entry listed with txt2img; load progress per component with precision; ready | US1 AS2–3 |
| 6 | Generate | Prompt "a red fox in snow, photo", seed 42, defaults | Progress encode → denoise 1–25 → decode; coherent 512×512; Save works | US1 AS4–5, SC-002 |
| 7 | Determinism | Repeat #6 | Pixel-identical | SC-003 |
| 8 | Schedulers | Repeat #6 with each scheduler (labels + descriptions in dropdown) | Image each time, no reload | US1 AS7, SC-009 |
| 9 | Sizes | Generate at 512×768 and 768×512 | `rebuild` stage, then images; no file prompts | US1 AS7, SC-011 |
| 10 | Validation | Steps 0, width 500, or empty prompt | Inline error; no generation | US1 AS8 |
| 11 | Fine-tune | Discover + add + load the fine-tune; repeat #6 | SD1.5; visibly different image | US1 AS9, SC-004 |
| 12 | Incomplete | Discover UNet-only file | SD1.5, incomplete; text encoder + VAE "missing" with sizes; Add disabled | US2 AS1, AS4 |
| 13 | Download | From #12, choose empty folder, download | Progress; components located; add → load → generate | US2 AS2 |
| 14 | Folder discovery | Discover the folder from #13 on its own | Complete SD1.5 model (diffusers layout) | US2 AS5, SC-005 |
| 15 | Existing files | From #12, pick VAE/text encoder files instead of downloading | Located if matching | US2 AS3 |
| 16 | No match | Discover the SDXL/unrelated file | Empty result with reason | US4 AS2 |
| 17 | Persistence | Reload page | Models listed; load prompts for access if needed; generates | US3, SC-012 |
| 18 | Moved files | Rename a model file, reload | Entry "missing files", file named; removable | US3 AS3 |
| 19 | Cancel | Cancel during download, load, generation | No partial file / available / loaded respectively | Edge cases |
| 20 | Network | DevTools Network during #5–#6 | Zero requests | SC-007 |
| 21 | Precision | #4–#6 on a device without float16 | float32 compute + conversions shown; generates | SC-010 |

Record time from #4 to the first image against SC-001 (under 5 minutes).
