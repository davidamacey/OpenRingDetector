---
description: Optional face recognition, its licence and what it stores.
---

# Face recognition

It is off by default. To recognise people you name:

```bash
bash scripts/download_models.sh --faces
```

Set `FACE_RECOGNITION=true` in `.env`, run `docker compose up -d`, then name a person from a clip the same way as a [car](known-visitors.md).

- **Licence:** the face models come from InsightFace. Their weights are for non-commercial research only. Check that your use is allowed.
- **Privacy:** while it is on, a face vector is stored for every clear face, also of people you have not named. It stays in the database after the clip is deleted. Guests may need to be told; check the law where the camera is.

`FACE_THRESHOLD` sets how alike a face has to be to match a named person.
