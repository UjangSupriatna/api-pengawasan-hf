---
title: API Pengawasan
emoji: 🛡️
colorFrom: green
colorTo: teal
sdk: docker
app_port: 7860
pinned: false
---

API Pengawasan Ujian (Proctoring) — Flask + OpenCV Haar Cascade

## Endpoint

**POST /predict**
- Body: `multipart/form-data`
- Fields: `file` (gambar), `user_id` (string)
- Response: `{"prediction": "Normal"}` atau `{"prediction": "Mencurigakan"}`

## Cara Pakai di CodeIgniter

```javascript
const formData = new FormData();
formData.append('file', blob, 'frame.jpg');
formData.append('user_id', '3');

fetch('https://ryuzeeng-api-pengawasan.hf.space/predict', {
    method: 'POST',
    body: formData
});
```
