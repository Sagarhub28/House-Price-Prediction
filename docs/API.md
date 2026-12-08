# API Reference

Run from the repository root after training:

```bash
uvicorn app.api:app --reload
```

- `GET /health` — confirms model availability and version.
- `POST /predict` — returns predicted price and an indicative residual range.

Example request:

```json
{
  "Area": 1800,
  "Bedrooms": 3,
  "Bathrooms": 2,
  "Age": 10,
  "Location": "Suburb",
  "Property_Type": "Apartment"
}
```

Interactive API docs: `http://127.0.0.1:8000/docs`.
