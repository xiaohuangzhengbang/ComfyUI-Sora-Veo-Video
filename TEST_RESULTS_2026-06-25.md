# Test Results 2026-06-25

Provider tested:

- `https://xn--1ys141f4ks.com`
- `https://img-api.xn--1ys141f4ks.com`

Key tested:

- The newer key exposed `sora-2` and the following Veo models:
  - `gemini-veo-3.1-generate-preview-4s`
  - `gemini-veo-3.1-generate-preview-6s`
  - `gemini-veo-3.1-generate-preview-8s`
  - `gemini-veo-3.1-generate-preview-ref-4s`
  - `gemini-veo-3.1-generate-preview-ref-6s`
  - `gemini-veo-3.1-generate-preview-ref-8s`

Observed behavior:

- `sora-2`
  - Task submission works.
  - Polling works.
  - Best retry reached high progress, but final status still failed with upstream `server_error`.

- `gemini-veo-*`
  - Task submission works.
  - Polling works.
  - Failures observed during upstream handoff with:
    - `408 timeout_error: system under load`
    - `429`

Conclusion:

- The node package is ready to use.
- The upstream provider is still unstable for video completion at the time of this test.
- Automatic retry support was added to the plugin so transient failures can be resubmitted from the saved payload.
- The exposed Veo option in the plugin was simplified to a single fixed image-to-video 8-second model.
