(function () {
  "use strict";

  var STATE_POLL_MS = 300;
  var LOG_POLL_MS = 1000;
  var FETCH_TIMEOUT_MS = 1500;
  var VIDEO_RETRY_MS = 2000;
  var ZOOM_STEP = 0.1;
  var ZOOM_DEBOUNCE_MS = 400;
  var CAMERA_SAVE_ERROR = "The camera setting was not saved. Try again.";

  var SYMBOLS = {
    GREEN: "\u2713",
    RED: "\u2715",
    AMBER: "?",
    NONE: "\u2014",
    ERROR: "!",
    DISCONNECTED: "\u2014"
  };

  var SCENE_LABELS = {
    EMPTY: "EMPTY",
    CAPACITOR: "CAPACITOR",
    OPEN_BOX: "OPEN BOX",
    CLOSED_BOX: "CLOSED BOX"
  };

  var els = {
    scenePill: document.getElementById("scenePill"),
    runPill: document.getElementById("runPill"),
    fpsPill: document.getElementById("fpsPill"),
    alertBar: document.getElementById("alertBar"),
    videoFeed: document.getElementById("videoFeed"),
    videoNote: document.getElementById("videoNote"),
    cameraControl: document.getElementById("cameraControl"),
    cameraHint: document.getElementById("cameraHint"),
    cameraCheckingRow: document.getElementById("cameraCheckingRow"),
    cameraAdjustBtn: document.getElementById("cameraAdjustBtn"),
    cameraZoomReadout: document.getElementById("cameraZoomReadout"),
    cameraAdjustRow: document.getElementById("cameraAdjustRow"),
    cameraZoomOutBtn: document.getElementById("cameraZoomOutBtn"),
    cameraZoomValue: document.getElementById("cameraZoomValue"),
    cameraZoomInBtn: document.getElementById("cameraZoomInBtn"),
    cameraZoomResetBtn: document.getElementById("cameraZoomResetBtn"),
    cameraStartBtn: document.getElementById("cameraStartBtn"),
    cameraDetectBtn: document.getElementById("cameraDetectBtn"),
    cameraDetectText: document.getElementById("cameraDetectText"),
    cameraError: document.getElementById("cameraError"),
    resultBanner: document.getElementById("resultBanner"),
    resultSymbol: document.getElementById("resultSymbol"),
    resultWord: document.getElementById("resultWord"),
    resultReason: document.getElementById("resultReason"),
    capTile: document.getElementById("capTile"),
    capValue: document.getElementById("capValue"),
    capSub: document.getElementById("capSub"),
    countTile: document.getElementById("countTile"),
    countValue: document.getElementById("countValue"),
    countSub: document.getElementById("countSub"),
    stickerTile: document.getElementById("stickerTile"),
    stickerValue: document.getElementById("stickerValue"),
    stickerSub: document.getElementById("stickerSub"),
    capBrand: document.getElementById("capBrand"),
    capRating: document.getElementById("capRating"),
    capVoltage: document.getElementById("capVoltage"),
    capTolerance: document.getElementById("capTolerance"),
    capDate: document.getElementById("capDate"),
    logBody: document.getElementById("logBody")
  };

  var lastVerdictKey = null;
  var videoRetryTimer = null;
  var cameraState = null;
  var lastStateData = null;
  var stateConnected = false;
  var stateFailed = false;
  var pendingZoom = null;
  var zoomTimer = null;
  var zoomInFlight = false;
  var cameraSeq = 0;
  var cameraZoomSeq = 0;
  var cameraError = "";

  function escapeHtml(value) {
    return String(value === null || value === undefined ? "" : value)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function textOrDash(value) {
    if (value === null || value === undefined) {
      return "\u2014";
    }
    var s = String(value).trim();
    return s.length > 0 ? s : "\u2014";
  }

  function setBanner(kind, symbol, word, reason) {
    var cls = "result-banner ";
    if (kind === "GREEN" || kind === "RED" || kind === "AMBER") {
      cls += "status-" + kind;
    } else {
      cls += "status-NEUTRAL";
    }
    els.resultBanner.className = cls;
    els.resultSymbol.textContent = symbol;
    els.resultWord.textContent = word;
    els.resultReason.textContent = reason;
  }

  function setTileStatus(tileEl, status) {
    var cls = "tile";
    if (status === "GREEN" || status === "RED" || status === "AMBER") {
      cls += " status-" + status;
    }
    tileEl.className = cls;
  }

  function showAlert(message) {
    if (message) {
      els.alertBar.textContent = message;
      els.alertBar.className = "alert-bar visible";
    } else {
      els.alertBar.textContent = "";
      els.alertBar.className = "alert-bar";
    }
  }

  function showDisconnected(reason) {
    // Never leave a stale GREEN on screen when /state stops answering.
    setBanner("NEUTRAL", SYMBOLS.DISCONNECTED, "NO CONNECTION", reason);
    showAlert(reason);
    setTileStatus(els.capTile, "NONE");
    setTileStatus(els.countTile, "NONE");
    setTileStatus(els.stickerTile, "NONE");
  }

  function formatTime(unixSeconds) {
    if (typeof unixSeconds !== "number" || !isFinite(unixSeconds)) {
      return "\u2014";
    }
    try {
      return new Date(unixSeconds * 1000).toLocaleTimeString();
    } catch (_err) {
      return "\u2014";
    }
  }

  function renderState(data) {
    if (!data || typeof data !== "object") {
      showDisconnected("No connection to QC state");
      return;
    }

    var scene = String(data.scene || "EMPTY");
    els.scenePill.textContent = "Scene: " + (SCENE_LABELS[scene] || scene);

    var runRating = data.run_rating;
    var capsRead = Number(data.capacitors_read || 0);
    els.runPill.textContent = runRating ? ("Run: " + runRating + " MFD (" + capsRead + ")") : ("Run: " + capsRead + " read");

    var fps = Number(data.fps);
    els.fpsPill.textContent = (isFinite(fps) ? fps.toFixed(1) : "0.0") + " FPS";

    // Error ALWAYS overrides any previous GREEN/RED/AMBER banner, except while adjusting.
    var err = data.error ? String(data.error).trim() : "";
    var status = String(data.status || "NONE").toUpperCase();
    var message = data.message ? String(data.message) : "";

    if (isDetectingOff()) {
      showAlert("");
      setBanner("NEUTRAL", SYMBOLS.NONE, "STOPPED", "Detection is off. Press Start detecting");
    } else if (isAdjusting()) {
      showAlert("");
      setBanner("NEUTRAL", SYMBOLS.NONE, "ADJUST", message || "Adjust the camera");
    } else if (err.length > 0) {
      setBanner("NEUTRAL", SYMBOLS.ERROR, "ERROR", err);
      showAlert(err);
    } else {
      showAlert("");
      if (status === "GREEN") {
        setBanner("GREEN", SYMBOLS.GREEN, "GREEN", message || "Pass");
      } else if (status === "RED") {
        setBanner("RED", SYMBOLS.RED, "RED", message || "Check failed");
      } else if (status === "AMBER") {
        setBanner("AMBER", SYMBOLS.AMBER, "AMBER", message || "Uncertain — check item");
      } else {
        setBanner("NEUTRAL", SYMBOLS.NONE, "READY", message || "Waiting");
      }
    }

    // Capacitor tile
    var lastCap = data.last_capacitor || null;
    if (lastCap && typeof lastCap === "object") {
      var capStatus = String(lastCap.status || "NONE").toUpperCase();
      setTileStatus(els.capTile, err ? "NONE" : capStatus);
      els.capValue.textContent = lastCap.rating ? (String(lastCap.rating) + " MFD") : (capStatus || "\u2014");
      els.capSub.textContent = capsRead + " read" + (lastCap.reason ? (" · " + String(lastCap.reason)) : "");

      var det = lastCap.details || {};
      els.capBrand.textContent = textOrDash(det.brand);
      var unit = det.unit ? (" " + String(det.unit)) : (det.rating ? " MFD" : "");
      els.capRating.textContent = det.rating ? (String(det.rating) + unit) : textOrDash(lastCap.rating);
      els.capVoltage.textContent = textOrDash(det.voltage);
      els.capTolerance.textContent = textOrDash(det.tolerance);
      els.capDate.textContent = textOrDash(det.date);
    } else {
      setTileStatus(els.capTile, "NONE");
      els.capValue.textContent = runRating ? (String(runRating) + " MFD") : "\u2014";
      els.capSub.textContent = capsRead + " read";
      els.capBrand.textContent = "\u2014";
      els.capRating.textContent = "\u2014";
      els.capVoltage.textContent = "\u2014";
      els.capTolerance.textContent = "\u2014";
      els.capDate.textContent = "\u2014";
    }

    // Count tile
    var count = data.count || null;
    if (count && typeof count === "object") {
      var cntStatus = String(count.status || "NONE").toUpperCase();
      setTileStatus(els.countTile, err ? "NONE" : cntStatus);
      els.countValue.textContent = String(count.count) + " / " + String(count.expected);
      var parts = [];
      var missingLen = Array.isArray(count.missing) ? count.missing.length : 0;
      var hiddenLen = Array.isArray(count.hidden) ? count.hidden.length : 0;
      var extraCnt = Number(count.extra || 0);
      if (missingLen > 0) parts.push(missingLen + " empty");
      if (hiddenLen > 0) parts.push(hiddenLen + " hidden");
      if (extraCnt > 0) parts.push(extraCnt + " extra");
      els.countSub.textContent = parts.length > 0 ? parts.join(", ") : String(count.reason || "Counted");
    } else {
      setTileStatus(els.countTile, "NONE");
      els.countValue.textContent = "\u2014";
      els.countSub.textContent = "Waiting";
    }

    // Sticker tile
    var label = data.label || null;
    if (label && typeof label === "object") {
      var lblStatus = String(label.status || "NONE").toUpperCase();
      setTileStatus(els.stickerTile, err ? "NONE" : lblStatus);
      if (!label.sticker_found) {
        els.stickerValue.textContent = "No sticker";
      } else {
        var rVal = label.rating_value !== null && label.rating_value !== undefined ? String(label.rating_value) + " MFD" : "?";
        var qVal = label.quantity !== null && label.quantity !== undefined ? ("QTY " + String(label.quantity)) : "QTY ?";
        els.stickerValue.textContent = "";
        var ratingLine = document.createElement("div");
        ratingLine.className = "tile-value-line";
        ratingLine.textContent = rVal;
        var qtyLine = document.createElement("div");
        qtyLine.className = "tile-value-line";
        qtyLine.textContent = qVal;
        els.stickerValue.appendChild(ratingLine);
        els.stickerValue.appendChild(qtyLine);
      }
      els.stickerSub.textContent = String(label.reason || "");
    } else {
      setTileStatus(els.stickerTile, "NONE");
      els.stickerValue.textContent = "\u2014";
      els.stickerSub.textContent = "Waiting";
    }

    // Trigger log refresh immediately when a new verdict appears.
    var vKey = data.verdict && data.verdict.box_id !== undefined ? String(data.verdict.box_id) : null;
    if (vKey !== lastVerdictKey) {
      lastVerdictKey = vKey;
      fetchLog();
    }
  }

  function renderLog(entries) {
    if (!Array.isArray(entries) || entries.length === 0) {
      els.logBody.innerHTML = '<tr><td colspan="7" class="empty-row">No finished boxes yet</td></tr>';
      return;
    }
    var html = "";
    for (var i = 0; i < entries.length; i++) {
      var row = entries[i] || {};
      var st = String(row.status || "NONE").toUpperCase();
      var badgeCls = (st === "GREEN" || st === "RED" || st === "AMBER") ? st : "NONE";
      var countText = (row.count !== null && row.count !== undefined)
        ? (String(row.count) + " / " + String(row.expected))
        : "\u2014";
      var stickerParts = [];
      if (row.label_rating !== null && row.label_rating !== undefined) {
        stickerParts.push(String(row.label_rating) + " MFD");
      }
      if (row.label_quantity !== null && row.label_quantity !== undefined) {
        stickerParts.push(String(row.label_quantity));
      }
      var stickerText = stickerParts.length > 0 ? stickerParts.join(" · ") : "\u2014";
      var reasons = Array.isArray(row.reasons) ? row.reasons.join(". ") : String(row.reasons || "");

      html += "<tr>"
        + "<td>" + escapeHtml(row.box_id !== undefined ? row.box_id : "\u2014") + "</td>"
        + '<td><span class="badge ' + escapeHtml(badgeCls) + '">' + escapeHtml(st) + "</span></td>"
        + "<td>" + escapeHtml(row.rating ? (String(row.rating) + " MFD") : "\u2014") + "</td>"
        + "<td>" + escapeHtml(countText) + "</td>"
        + "<td>" + escapeHtml(stickerText) + "</td>"
        + "<td>" + escapeHtml(reasons || "\u2014") + "</td>"
        + "<td>" + escapeHtml(formatTime(row.finished_at)) + "</td>"
        + "</tr>";
    }
    els.logBody.innerHTML = html;
  }

  function clampZoom(value, cam) {
    var minZ = (cam && typeof cam.min_zoom === "number" && isFinite(cam.min_zoom)) ? cam.min_zoom : 1.0;
    var maxZ = (cam && typeof cam.max_zoom === "number" && isFinite(cam.max_zoom)) ? cam.max_zoom : 5.0;
    var num = Number(value);
    if (!isFinite(num)) {
      num = minZ;
    }
    var rounded = Math.round(num * 10) / 10;
    if (rounded < minZ) {
      return Math.round(minZ * 10) / 10;
    }
    if (rounded > maxZ) {
      return Math.round(maxZ * 10) / 10;
    }
    return rounded;
  }

  function formatZoom(value) {
    var num = Number(value);
    return (isFinite(num) ? num.toFixed(1) : "1.0") + "x";
  }

  function isValidCamera(data) {
    return Boolean(
      data
      && typeof data === "object"
      && typeof data.adjusting === "boolean"
      && typeof data.zoom === "number"
      && isFinite(data.zoom)
    );
  }

  function parseDetecting(data) {
    if (data && typeof data.detecting === "boolean") {
      return data.detecting;
    }
    return true;
  }

  function isAdjusting() {
    return Boolean(cameraState && cameraState.adjusting);
  }

  function isDetectingOff() {
    return Boolean(cameraState && cameraState.detecting === false);
  }

  function clearPendingZoom() {
    if (zoomTimer !== null) {
      clearTimeout(zoomTimer);
      zoomTimer = null;
    }
    pendingZoom = null;
    zoomInFlight = false;
  }

  function refreshBannerIfConnected() {
    if (stateConnected && lastStateData) {
      renderState(lastStateData);
    }
  }

  function renderCamera() {
    if (!cameraState) {
      els.cameraControl.hidden = true;
      return;
    }
    els.cameraControl.hidden = false;
    var shownZoom = pendingZoom !== null ? pendingZoom : cameraState.zoom;
    var zoomText = formatZoom(shownZoom);

    if (cameraState.adjusting) {
      els.cameraHint.hidden = false;
      els.cameraAdjustRow.hidden = false;
      els.cameraCheckingRow.hidden = true;
      els.cameraZoomValue.textContent = zoomText;
      els.cameraZoomOutBtn.disabled = shownZoom <= cameraState.min_zoom + 0.001;
      els.cameraZoomInBtn.disabled = shownZoom >= cameraState.max_zoom - 0.001;
    } else {
      els.cameraHint.hidden = true;
      els.cameraAdjustRow.hidden = true;
      els.cameraCheckingRow.hidden = false;
      els.cameraZoomReadout.textContent = zoomText;
    }

    if (cameraState.detecting === false) {
      els.cameraDetectBtn.textContent = "Start detecting";
      els.cameraDetectBtn.className = "btn btn-main";
      els.cameraDetectText.textContent = "Detection is off";
      els.cameraDetectText.hidden = false;
    } else {
      els.cameraDetectBtn.textContent = "Stop detecting";
      els.cameraDetectBtn.className = "btn btn-quiet";
      els.cameraDetectText.textContent = "";
      els.cameraDetectText.hidden = true;
    }

    if (cameraError) {
      els.cameraError.textContent = cameraError;
      els.cameraError.hidden = false;
    } else {
      els.cameraError.textContent = "";
      els.cameraError.hidden = true;
    }
  }

  function hideCamera() {
    var wasAdjusting = isAdjusting();
    var wasDetectingOff = isDetectingOff();
    cameraState = null;
    cameraError = "";
    clearPendingZoom();
    renderCamera();
    if (wasAdjusting !== isAdjusting() || wasDetectingOff !== isDetectingOff()) {
      refreshBannerIfConnected();
    }
  }

  async function fetchJson(url, options) {
    var controller = typeof AbortController === "function" ? new AbortController() : null;
    var timer = controller ? setTimeout(function () { controller.abort(); }, FETCH_TIMEOUT_MS) : null;
    var init = {
      cache: "no-store",
      signal: controller ? controller.signal : undefined
    };
    if (options && typeof options === "object") {
      for (var key in options) {
        if (Object.prototype.hasOwnProperty.call(options, key)) {
          init[key] = options[key];
        }
      }
    }
    try {
      var response = await fetch(url, init);
      if (!response.ok) {
        var httpErr = new Error("HTTP " + response.status);
        httpErr.status = response.status;
        throw httpErr;
      }
      return await response.json();
    } finally {
      if (timer !== null) {
        clearTimeout(timer);
      }
    }
  }

  async function fetchState() {
    try {
      var data = await fetchJson("/state");
      var wasFailed = stateFailed;
      stateFailed = false;
      stateConnected = true;
      lastStateData = data;
      renderState(data);
      if (wasFailed) {
        reloadVideo();
      }
    } catch (_err) {
      stateFailed = true;
      stateConnected = false;
      showDisconnected("No connection to QC app. Do not pass boxes.");
    }
  }

  function fetchCamera() {
    var seq = cameraSeq;
    fetchJson("/camera").then(function (data) {
      if (seq !== cameraSeq) {
        return;
      }
      if (!isValidCamera(data)) {
        hideCamera();
        return;
      }
      var wasAdjusting = isAdjusting();
      var wasDetectingOff = isDetectingOff();
      var keepZoom = zoomTimer !== null || pendingZoom !== null || zoomInFlight;
      var nextMin = (typeof data.min_zoom === "number" && isFinite(data.min_zoom)) ? data.min_zoom : 1.0;
      var nextMax = (typeof data.max_zoom === "number" && isFinite(data.max_zoom)) ? data.max_zoom : 5.0;
      cameraState = {
        adjusting: data.adjusting,
        detecting: parseDetecting(data),
        zoom: (keepZoom && cameraState) ? cameraState.zoom : data.zoom,
        min_zoom: nextMin,
        max_zoom: nextMax
      };
      renderCamera();
      if (wasAdjusting !== isAdjusting() || wasDetectingOff !== isDetectingOff()) {
        refreshBannerIfConnected();
      }
    }).catch(function (err) {
      if (seq !== cameraSeq) {
        return;
      }
      if (err && err.status === 404) {
        hideCamera();
      }
    });
  }

  function postCamera(body, zoomSeqAtStart) {
    var includesZoom = Object.prototype.hasOwnProperty.call(body, "zoom");
    if (includesZoom) {
      zoomInFlight = true;
    }
    cameraSeq += 1;
    fetchJson("/camera", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body)
    }).then(function (data) {
      if (includesZoom && zoomSeqAtStart === cameraZoomSeq) {
        zoomInFlight = false;
        pendingZoom = null;
      }
      if (!isValidCamera(data)) {
        cameraError = CAMERA_SAVE_ERROR;
        renderCamera();
        return;
      }
      var wasAdjusting = isAdjusting();
      var wasDetectingOff = isDetectingOff();
      var prevMin = cameraState ? cameraState.min_zoom : 1.0;
      var prevMax = cameraState ? cameraState.max_zoom : 5.0;
      cameraSeq += 1;
      cameraError = "";
      cameraState = {
        adjusting: data.adjusting,
        detecting: parseDetecting(data),
        zoom: data.zoom,
        min_zoom: (typeof data.min_zoom === "number" && isFinite(data.min_zoom)) ? data.min_zoom : prevMin,
        max_zoom: (typeof data.max_zoom === "number" && isFinite(data.max_zoom)) ? data.max_zoom : prevMax
      };
      renderCamera();
      if (wasAdjusting !== isAdjusting() || wasDetectingOff !== isDetectingOff()) {
        refreshBannerIfConnected();
      }
    }).catch(function () {
      if (includesZoom && zoomSeqAtStart === cameraZoomSeq) {
        zoomInFlight = false;
        pendingZoom = null;
      }
      cameraError = CAMERA_SAVE_ERROR;
      renderCamera();
    });
  }

  function queueZoom(nextZoom) {
    if (!cameraState) {
      return;
    }
    pendingZoom = clampZoom(nextZoom, cameraState);
    cameraZoomSeq += 1;
    cameraSeq += 1;
    cameraError = "";
    var zSeq = cameraZoomSeq;
    if (zoomTimer !== null) {
      clearTimeout(zoomTimer);
    }
    renderCamera();
    zoomTimer = setTimeout(function () {
      zoomTimer = null;
      postCamera({ zoom: pendingZoom }, zSeq);
    }, ZOOM_DEBOUNCE_MS);
  }

  function setAdjusting(nextAdjusting) {
    if (!cameraState) {
      return;
    }
    var body = { adjusting: Boolean(nextAdjusting) };
    var zSeq = cameraZoomSeq;
    if (zoomTimer !== null) {
      clearTimeout(zoomTimer);
      zoomTimer = null;
    }
    if (pendingZoom !== null) {
      cameraZoomSeq += 1;
      zSeq = cameraZoomSeq;
      body.zoom = pendingZoom;
    }
    postCamera(body, zSeq);
  }

  function setDetecting(nextDetecting) {
    if (!cameraState) {
      return;
    }
    postCamera({ detecting: Boolean(nextDetecting) }, cameraZoomSeq);
  }

  function pollStateAndCamera() {
    fetchState();
    fetchCamera();
  }

  els.cameraAdjustBtn.addEventListener("click", function () {
    setAdjusting(true);
  });

  els.cameraStartBtn.addEventListener("click", function () {
    setAdjusting(false);
  });

  els.cameraDetectBtn.addEventListener("click", function () {
    if (!cameraState) {
      return;
    }
    setDetecting(cameraState.detecting === false);
  });

  els.cameraZoomOutBtn.addEventListener("click", function () {
    if (!cameraState) {
      return;
    }
    var current = pendingZoom !== null ? pendingZoom : cameraState.zoom;
    queueZoom(current - ZOOM_STEP);
  });

  els.cameraZoomInBtn.addEventListener("click", function () {
    if (!cameraState) {
      return;
    }
    var current = pendingZoom !== null ? pendingZoom : cameraState.zoom;
    queueZoom(current + ZOOM_STEP);
  });

  els.cameraZoomResetBtn.addEventListener("click", function () {
    queueZoom(1.0);
  });

  async function fetchLog() {
    try {
      var entries = await fetchJson("/log");
      renderLog(entries);
    } catch (_err) {
      // State poller already shows the connection alert.
    }
  }

  function reloadVideo() {
    if (videoRetryTimer !== null) {
      clearTimeout(videoRetryTimer);
      videoRetryTimer = null;
    }
    els.videoFeed.src = "/video?t=" + Date.now();
  }

  els.videoFeed.addEventListener("load", function () {
    els.videoNote.className = "video-note";
    if (videoRetryTimer !== null) {
      clearTimeout(videoRetryTimer);
      videoRetryTimer = null;
    }
  });

  els.videoFeed.addEventListener("error", function () {
    els.videoNote.className = "video-note visible";
    if (videoRetryTimer === null) {
      videoRetryTimer = setTimeout(function () {
        videoRetryTimer = null;
        reloadVideo();
      }, VIDEO_RETRY_MS);
    }
  });

  pollStateAndCamera();
  fetchLog();
  setInterval(pollStateAndCamera, STATE_POLL_MS);
  setInterval(fetchLog, LOG_POLL_MS);
})();
