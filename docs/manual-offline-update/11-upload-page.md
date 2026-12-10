# 11 — Install the field extraction page

Copy these two files from `final-source/` **together**.

- `app/review_ui/static/test_page.html`
- `app/review_ui/static/review_ui.js`

Open `/ui/test_page.html` from the running API, choose a document, and enter the
field names separated by commas. The page displays the document status and the
requested values as JSON. For example:

```json
{"status":"completed","fields":{"bank_name":"Canara Bank"}}
```

Reload any open upload tab after replacing the files.
