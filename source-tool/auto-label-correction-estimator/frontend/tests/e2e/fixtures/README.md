# End-to-end test fixtures

Recorded responses of a local `alce v5-serve` (V5 product API, `v5-qc-protocol-1`), captured on
2026-12-14 before the UI restructuring and used both as Playwright fixtures and as the before/after
reference of the payloads. They are served by `../mock.ts`; the tests never call a real server.

| File | Endpoint |
|---|---|
| `health.json` | `GET /v5/health` |
| `batches.json` | `GET /v5/batches` |
| `batch__batch-6b4c9961ff8c__{0.1,0.05,0.02}.json` | `GET /v5/batches/{id}?target=` (10-image sample batch) |
| `image__bcd02ab4-27b39461.json`, `image__b3e72283-595c3576.json` | `GET /v5/images/{id}` (inference mode) |
| `research.json` | `GET /v5/research` |
| `cases.json` | `GET /v5/cases` |
| `cvat_group_tasks.json` | `GET /v5/cvat/group-tasks` (local CVAT sandbox) |
| `cvat_plan__batch-6b4c9961ff8c__0.05.json` | `GET /v5/batches/{id}/cvat?target=0.05` |

## What was changed or left out

- **CVAT addresses:** every CVAT task URL is replaced by `https://cvat.example.invalid/tasks/<id>`.
- **Assignees:** set to `null`.
- **No credentials or machine paths:** none appear in these files. The capture script checked for them.
- **No ground truth:** image payloads are inference mode only (`uses_ground_truth: false`). The
  evaluation variants, which carry BDD100K annotations, are not included.
- **No images:** BDD100K photos are not included. `mock.ts` answers every image file request with a
  neutral 1280×720 gradient.
- **`research.json` is newer than the other files:** it was re-recorded after the display field
  `effort.level_macro_f1` was added. All other fields equal the earlier recording.
- **Mocked responses:** `mock.ts` creates three kinds of response, each marked in the code:
  - CVAT status;
  - CVAT task creation;
  - batch upload, which returns the recorded sample batch.

  None of these responses is presented as a measured result.

The image ids, class names, predicted boxes and every number are the server's real output on
BDD100K `final_test` images.
