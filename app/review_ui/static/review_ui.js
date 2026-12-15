/* Shared vanilla JavaScript for the RBI complaint OCR reviewer pages (WS-G).
 *
 * Loaded by BOTH test_page.html and review.html as a *classic* script, not a
 * module: browsers block ES-module imports over file://, and one of the two
 * ways these pages must work is "double-click the file on a machine that has
 * no server". Everything hangs off the single global `RUI`.
 *
 * Air-gapped by construction: the only network call any function here makes is
 * to the API base URL the operator typed into the page. There is no CDN, no
 * font, no telemetry, no `eval`, and no `innerHTML` - every piece of envelope
 * data reaches the DOM through textContent, so a complaint containing "<script>"
 * is displayed, never executed.
 *
 * ES5 syntax on purpose (var, function, string concatenation). There is no
 * transpiler in this project and there never will be one.
 */
(function (global) {
  "use strict";

  /* The one absolute URL in this project's front end: a loopback default the
   * operator overwrites in the "API base" box. Never contacted unless the page
   * is opened from disk and the operator leaves it as-is. */
  var DEFAULT_API_BASE = "http://127.0.0.1:8000"; /* API-BASE-PLACEHOLDER */

  /* ------------------------------------------------------------------ DOM */

  function q(selector, root) {
    return (root || document).querySelector(selector);
  }

  function el(tag, options) {
    var node = document.createElement(tag);
    var opts = options || {};
    if (opts.className) { node.className = opts.className; }
    if (opts.id) { node.id = opts.id; }
    if (opts.text !== undefined && opts.text !== null) {
      node.textContent = String(opts.text);
    }
    if (opts.title) { node.title = String(opts.title); }
    if (opts.attrs) {
      Object.keys(opts.attrs).forEach(function (name) {
        node.setAttribute(name, String(opts.attrs[name]));
      });
    }
    if (opts.children) {
      opts.children.forEach(function (child) {
        if (child) { node.appendChild(child); }
      });
    }
    return node;
  }

  function clear(node) {
    while (node && node.firstChild) { node.removeChild(node.firstChild); }
    return node;
  }

  function chip(label, className) {
    return el("li", { className: "chip" + (className ? " " + className : ""), text: label });
  }

  function chipList(labels, className) {
    var list = el("ul", { className: "chips" });
    (labels || []).forEach(function (label) {
      list.appendChild(chip(label, className));
    });
    return list;
  }

  function kvList(pairs) {
    var dl = el("dl", { className: "kv" });
    pairs.forEach(function (pair) {
      if (pair[1] === undefined) { return; }
      dl.appendChild(el("dt", { text: pair[0] }));
      dl.appendChild(el("dd", { text: pair[1] === null ? "—" : String(pair[1]) }));
    });
    return dl;
  }

  function setStatus(node, message, kind) {
    if (!node) { return; }
    node.className = "status" + (kind ? " " + kind : "");
    node.textContent = message || "";
  }

  /* -------------------------------------------------------------- format */

  function pct(value) {
    if (value === null || value === undefined || isNaN(value)) { return "—"; }
    return (Number(value) * 100).toFixed(1) + "%";
  }

  function tri(value) {
    if (value === true) { return "pass"; }
    if (value === false) { return "FAIL"; }
    return "—";
  }

  function orDash(value) {
    if (value === null || value === undefined || value === "") { return "—"; }
    return String(value);
  }

  function bboxText(bbox) {
    if (!bbox || bbox.length !== 8) { return "—"; }
    var b = bboxBounds(bbox);
    return "x" + Math.round(b.x) + " y" + Math.round(b.y) +
      " w" + Math.round(b.w) + " h" + Math.round(b.h);
  }

  /* ----------------------------------------------------------------- API */

  function normaliseBase(value) {
    var base = String(value || "").trim();
    if (!base) { base = defaultApiBase(); }
    return base.replace(/\/+$/, "");
  }

  function defaultApiBase() {
    /* Served by the API: talk to the origin that served this page. Opened from
     * disk (file:), there is no origin, so fall back to the loopback default. */
    if (global.location && /^https?:$/.test(global.location.protocol)) {
      return global.location.origin;
    }
    return DEFAULT_API_BASE;
  }

  function apiUrl(base, path) {
    return normaliseBase(base) + path;
  }

  function describeError(error, base) {
    var message = (error && error.message) ? error.message : String(error);
    var fromDisk = global.location && global.location.protocol === "file:";
    if (fromDisk && /fetch|network|failed/i.test(message)) {
      message += " — this page was opened from disk (file://), so the " +
        "browser sends Origin: null. Either serve this page from the API " +
        "itself, or allow the null origin in the API's CORS settings. " +
        "Checked base: " + normaliseBase(base);
    }
    return message;
  }

  function readResponse(response) {
    return response.text().then(function (body) {
      var payload = null;
      var parseError = null;
      if (body) {
        try { payload = JSON.parse(body); } catch (err) { parseError = err; }
      }
      if (!response.ok) {
        var detail = payload && (payload.detail || payload.message || payload.code);
        if (response.status === 422 && Array.isArray(detail) && detail.some(function (item) {
          return item.type === "missing" && Array.isArray(item.loc) &&
            item.loc[0] === "body" && item.loc[1] === "requested_fields";
        })) {
          throw new Error("The API did not receive Fields to extract. Reload the upload page and enter at least one field before uploading.");
        }
        throw new Error("HTTP " + response.status + " " + response.statusText +
          (detail ? " — " + JSON.stringify(detail) : (body ? " — " + body.slice(0, 300) : "")));
      }
      if (parseError) {
        throw new Error("response was not JSON: " + body.slice(0, 200));
      }
      return payload;
    });
  }

  // `synthetic` is the provenance declaration the laptop profile requires
  // (PLAN.md invariant 6). It is sent on every upload, including as "false",
  // so the server sees an explicit statement rather than a missing field —
  // omitting it entirely is what made every upload through this page fail
  // under the default profile with a residency violation.
  function submitRequestedDocument(base, options) {
    var form = new FormData();
    form.append("file", options.file, options.file.name);
    form.append("synthetic", options.synthetic ? "true" : "false");
    form.append("requested_fields", options.requestedFields);
    return global.fetch(apiUrl(base, "/v1/documents"), {
      method: "POST",
      body: form
    }).then(readResponse);
  }

  function fetchHealth(base) {
    return global.fetch(apiUrl(base, "/healthz")).then(readResponse);
  }

  /* ------------------------------------------------------------ envelope */

  function looksLikeEnvelope(value) {
    return !!(value && typeof value === "object" &&
      value.bounce_decision && value.schema_version);
  }

  /* The API may hand back the envelope itself or wrap it; accept both rather
   * than guessing one and rendering an empty page against the other. */
  function unwrapEnvelope(payload, depth) {
    var level = depth || 0;
    if (looksLikeEnvelope(payload)) { return payload; }
    if (!payload || typeof payload !== "object" || level > 3) { return null; }
    var keys = ["envelope", "result", "result_envelope", "data", "document"];
    for (var i = 0; i < keys.length; i += 1) {
      if (payload[keys[i]]) {
        var found = unwrapEnvelope(payload[keys[i]], level + 1);
        if (found) { return found; }
      }
    }
    return null;
  }

  function fieldRows(envelope) {
    var doc = envelope && envelope.document;
    if (!doc || !doc.fields) { return []; }
    return Object.keys(doc.fields).sort().flatMap(function (name) {
      var values = doc.fields[name];
      return (Array.isArray(values) ? values : [values]).map(function (field) {
        return { name: name, field: field };
      });
    });
  }

  function isFlagged(field) {
    if (!field) { return false; }
    if (field.validator_passed === false) { return true; }
    return !!(field.flags && field.flags.length);
  }

  function flaggedRows(envelope) {
    return fieldRows(envelope).filter(function (row) { return isFlagged(row.field); });
  }

  /* ------------------------------------------------------------ geometry */

  function bboxBounds(bbox) {
    var xs = [bbox[0], bbox[2], bbox[4], bbox[6]];
    var ys = [bbox[1], bbox[3], bbox[5], bbox[7]];
    var x = Math.min.apply(null, xs);
    var y = Math.min.apply(null, ys);
    return { x: x, y: y, w: Math.max.apply(null, xs) - x, h: Math.max.apply(null, ys) - y };
  }

  /* Never trust a measured container width below this: a panel that has not
   * been laid out yet (or is in a hidden pane) reports a few pixels, and a
   * 32-pixel-wide evidence crop is not evidence. */
  var MIN_CANVAS_WIDTH = 320;

  function availableWidth(canvas, override, fallback) {
    var measured = canvas.parentNode ? canvas.parentNode.clientWidth : 0;
    return Math.max(MIN_CANVAS_WIDTH, override || measured || fallback);
  }

  /* Draw a padded crop around one bbox - the "field beside its evidence" view. */
  function drawCrop(canvas, image, bbox, options) {
    var opts = options || {};
    var pad = opts.pad === undefined ? 28 : opts.pad;
    var bounds = bboxBounds(bbox);
    var sx = Math.max(0, bounds.x - pad);
    var sy = Math.max(0, bounds.y - pad);
    var sw = Math.min(image.naturalWidth - sx, bounds.w + pad * 2);
    var sh = Math.min(image.naturalHeight - sy, bounds.h + pad * 2);
    if (sw <= 0 || sh <= 0) { return 0; }
    var limit = availableWidth(canvas, opts.maxWidth, 640);
    var scale = Math.min(3, limit / sw);
    canvas.width = Math.max(1, Math.round(sw * scale));
    canvas.height = Math.max(1, Math.round(sh * scale));
    var ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(image, sx, sy, sw, sh, 0, 0, canvas.width, canvas.height);
    ctx.beginPath();
    ctx.moveTo((bbox[0] - sx) * scale, (bbox[1] - sy) * scale);
    ctx.lineTo((bbox[2] - sx) * scale, (bbox[3] - sy) * scale);
    ctx.lineTo((bbox[4] - sx) * scale, (bbox[5] - sy) * scale);
    ctx.lineTo((bbox[6] - sx) * scale, (bbox[7] - sy) * scale);
    ctx.closePath();
    ctx.lineWidth = 2;
    ctx.strokeStyle = "rgba(181, 53, 42, 1)";
    ctx.stroke();
    return scale;
  }

  /* --------------------------------------------------------------- image */

  function isPdf(file) {
    return !!file && (file.type === "application/pdf" ||
      /\.pdf$/i.test(file.name || ""));
  }

  function imageFromDataUrl(dataUrl) {
    return new Promise(function (resolve, reject) {
      var image = new Image();
      image.onload = function () { resolve(image); };
      image.onerror = function () { reject(new Error("the browser could not decode that image")); };
      image.src = dataUrl;
    });
  }

  /* Read the uploaded file in the browser. The service never sends the page
   * image back, so this is the only way the overlay can exist without a second
   * round trip - and it keeps the image on the reviewer's machine. */
  function loadImageFile(file) {
    if (!file) { return Promise.reject(new Error("no file chosen")); }
    if (isPdf(file)) {
      return Promise.reject(new Error(
        "PDF preview is not available: rasterising a PDF needs a library, and " +
        "this page ships no third-party code (the deployment is air-gapped). " +
        "Upload a page image to see evidence boxes, or read the coordinates in " +
        "the fields table."));
    }
    return new Promise(function (resolve, reject) {
      var reader = new FileReader();
      reader.onerror = function () { reject(new Error("could not read that file")); };
      reader.onload = function () {
        imageFromDataUrl(reader.result).then(function (image) {
          resolve({ image: image, dataUrl: reader.result });
        }, reject);
      };
      reader.readAsDataURL(file);
    });
  }

  /* ------------------------------------------------------------ keyboard */

  function isTypingTarget(node) {
    if (!node) { return false; }
    var tag = node.tagName;
    return tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || node.isContentEditable;
  }

  /* Keyboard-first (PRD P1-1): every review action has a key, and the keys are
   * ignored while the reviewer is typing a correction, except Escape. */
  function bindKeys(map) {
    document.addEventListener("keydown", function (event) {
      if (event.ctrlKey || event.metaKey || event.altKey) { return; }
      var key = event.key;
      if (isTypingTarget(event.target) && key !== "Escape") { return; }
      var handler = map[key] || map[String(key).toLowerCase()];
      if (!handler) { return; }
      event.preventDefault();
      handler(event);
    });
  }

  /* ------------------------------------------------------------ download */

  function downloadJSON(filename, payload) {
    var blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    var url = URL.createObjectURL(blob);
    var anchor = el("a", { attrs: { download: filename } });
    anchor.href = url;
    document.body.appendChild(anchor);
    anchor.click();
    document.body.removeChild(anchor);
    setTimeout(function () { URL.revokeObjectURL(url); }, 2000);
  }

  global.RUI = {
    q: q,
    el: el,
    clear: clear,
    chipList: chipList,
    kvList: kvList,
    setStatus: setStatus,
    pct: pct,
    tri: tri,
    orDash: orDash,
    bboxText: bboxText,
    defaultApiBase: defaultApiBase,
    describeError: describeError,
    submitRequestedDocument: submitRequestedDocument,
    fetchHealth: fetchHealth,
    unwrapEnvelope: unwrapEnvelope,
    fieldRows: fieldRows,
    flaggedRows: flaggedRows,
    isFlagged: isFlagged,
    drawCrop: drawCrop,
    loadImageFile: loadImageFile,
    bindKeys: bindKeys,
    downloadJSON: downloadJSON
  };
})(window);
