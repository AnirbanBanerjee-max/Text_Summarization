(() => {
  "use strict";

  const state = {
    models: [],
    history: [],
    presets: [],
    currentSummary: null,
    datasetSplit: "test",
    datasetOffset: 0,
    datasetLimit: 6,
    datasetTotal: 0,
    rougeChart: null,
    datasetChart: null,
    evalPollTimer: null,
  };

  const TAB_META = {
    studio: ["Summarize Studio", "Transform long dialogues, meetings, PDFs, and articles into crisp AI summaries."],
    dataset: ["Dataset & Pipeline", "Inspect the 5-stage ML pipeline and benchmark models on real SAMSum test samples."],
    metrics: ["Evaluation & Metrics", "Measure real ROUGE-1, ROUGE-2, ROUGE-L, and ROUGE-Lsum performance scores."],
    logs: ["Logs & API", "Live application logs and ready-to-use FastAPI endpoint snippets."],
  };

  const $ = (id) => document.getElementById(id);

  function toast(msg, type = "success") {
    const el = document.createElement("div");
    el.className = `toast ${type}`;
    el.textContent = msg;
    $("toastContainer").appendChild(el);
    setTimeout(() => {
      el.style.opacity = "0";
      setTimeout(() => el.remove(), 220);
    }, 2800);
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function formatReadTime(words) {
    const sec = Math.max(0, Math.round((words / 200) * 60));
    if (sec < 60) return `${sec}s`;
    return `${Math.floor(sec / 60)}m ${sec % 60}s`;
  }

  // ---- Theme ----
  function initTheme() {
    const saved = localStorage.getItem("summaryai_theme") || "dark";
    document.documentElement.setAttribute("data-theme", saved);
    updateThemeLabel(saved);
    $("themeToggle").addEventListener("click", () => {
      const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      localStorage.setItem("summaryai_theme", next);
      updateThemeLabel(next);
      if (state.rougeChart) refreshMetrics();
      if (state.datasetChart) loadDataset(state.datasetSplit, state.datasetOffset);
    });
  }

  function updateThemeLabel(theme) {
    $("themeLabel").textContent = theme === "dark" ? "Light" : "Dark";
  }

  // ---- Tabs ----
  function switchTab(tabId) {
    document.querySelectorAll(".nav-item").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabId));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${tabId}`));
    const [title, sub] = TAB_META[tabId] || TAB_META.studio;
    $("pageTitle").textContent = title;
    $("pageSubtitle").textContent = sub;

    if (tabId === "dataset") {
      loadStatus();
      loadDataset(state.datasetSplit, state.datasetOffset);
    } else if (tabId === "metrics") {
      refreshMetrics();
      loadStatus();
    } else if (tabId === "logs") {
      loadLogs();
    }
  }

  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  // ---- Input stats & controls ----
  function updateInputStats() {
    const text = $("inputText").value;
    const words = text.trim() ? text.trim().split(/\s+/).length : 0;
    $("inputWordBadge").textContent = `${words} word${words === 1 ? "" : "s"}`;
    $("inputMetaChars").textContent = `${text.length.toLocaleString()} characters`;
    $("inputMetaRead").textContent = `${formatReadTime(words)} read`;
  }

  $("inputText").addEventListener("input", updateInputStats);
  $("clearInputBtn").addEventListener("click", () => {
    $("inputText").value = "";
    updateInputStats();
  });

  $("lengthPresets").addEventListener("click", (e) => {
    const btn = e.target.closest(".seg-btn");
    if (!btn) return;
    document.querySelectorAll("#lengthPresets .seg-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    $("minLenRange").value = btn.dataset.min;
    $("maxLenRange").value = btn.dataset.max;
    $("minLenVal").textContent = btn.dataset.min;
    $("maxLenVal").textContent = btn.dataset.max;
  });

  $("toggleAdvanced").addEventListener("click", () => {
    const panel = $("advancedPanel");
    const isHidden = panel.classList.toggle("hidden");
    $("toggleAdvanced").textContent = isHidden ? "Advanced ▾" : "Advanced ▴";
  });

  [
    ["minLenRange", "minLenVal"],
    ["maxLenRange", "maxLenVal"],
    ["beamsRange", "beamsVal"],
    ["penaltyRange", "penaltyVal"],
    ["evalSamplesRange", "evalSamplesVal"],
  ].forEach(([inputId, valId]) => {
    $(inputId).addEventListener("input", () => {
      $(valId).textContent = $(inputId).value;
    });
  });

  // ---- File Upload ----
  $("fileInput").addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const fd = new FormData();
    fd.append("file", file);
    try {
      const res = await fetch("/api/upload", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Upload failed");
      $("inputText").value = data.text;
      updateInputStats();
      toast(`Loaded ${data.filename} (${data.word_count} words)`);
    } catch (err) {
      toast(err.message, "error");
    } finally {
      e.target.value = "";
    }
  });

  // ---- API Loaders ----
  async function loadModels() {
    try {
      const res = await fetch("/api/models");
      const data = await res.json();
      state.models = data.models || [];
      const opts = state.models
        .map(
          (m) =>
            `<option value="${escapeHtml(m.id)}" ${m.default ? "selected" : ""}>${escapeHtml(m.name)}${
              m.cached ? " ✓" : ""
            }</option>`
        )
        .join("");
      $("modelSelect").innerHTML = opts;
      $("evalModelSelect").innerHTML = opts;
    } catch (err) {
      console.error("Failed loading models:", err);
    }
  }

  async function loadPresets() {
    try {
      const res = await fetch("/api/presets");
      const data = await res.json();
      state.presets = data.presets || [];
      $("presetPills").innerHTML = state.presets
        .map(
          (p) =>
            `<button class="preset-pill" data-id="${escapeHtml(p.id)}">${escapeHtml(p.title)}</button>`
        )
        .join("");
      $("presetPills").querySelectorAll(".preset-pill").forEach((btn) => {
        btn.addEventListener("click", () => {
          const found = state.presets.find((p) => p.id === btn.dataset.id);
          if (found) {
            $("inputText").value = found.text;
            updateInputStats();
            toast(`Loaded "${found.title}"`);
          }
        });
      });
    } catch (err) {
      console.error(err);
    }
  }

  async function loadStatus() {
    try {
      const res = await fetch("/api/status");
      const data = await res.json();
      const isCuda = data.cuda_available;
      $("deviceBadge").textContent = isCuda ? "GPU · CUDA Active" : "CPU Mode";
      $("gpuNameText").textContent = isCuda ? data.gpu_name : `PyTorch ${data.torch_version}`;
      $("kpiTotalRuns").textContent = data.history_count ?? 0;

      const stages = data.pipeline_stages || [];
      const completed = stages.filter((s) => s.status === "completed").length;
      $("kpiPipelineStatus").textContent = `${completed}/${stages.length} Ready`;
      $("kpiPipelineHint").textContent =
        completed >= 4 ? "Inference & dataset live" : "Preparing artifacts";

      // Render pipeline cards
      $("pipelineTrack").innerHTML = stages
        .map((s) => {
          const badgeCls =
            s.status === "completed" ? "success" : s.status === "error" ? "warning" : "subtle";
          return `
            <div class="stage-card ${escapeHtml(s.status)}">
              <div class="stage-top">
                <span class="stage-num">STAGE 0${s.stage}</span>
                <span class="badge ${badgeCls}">${escapeHtml(s.status)}</span>
              </div>
              <div class="stage-name">${escapeHtml(s.name)}</div>
              <div class="stage-detail">${escapeHtml(s.detail)}</div>
              <div class="stage-path">${escapeHtml(s.path)}</div>
            </div>`;
        })
        .join("");

      // Runtime info
      $("runtimeInfo").innerHTML = [
        ["Device", isCuda ? "CUDA GPU" : "CPU"],
        ["Accelerator", data.gpu_name || "Standard CPU"],
        ["PyTorch", data.torch_version],
        ["Transformers", data.transformers_version],
        ["Loaded Model", data.model?.model_id || "Loads on demand"],
        ["Default Checkpoint", data.default_model],
      ]
        .map(
          ([k, v]) => `
          <div class="kv-item">
            <div class="kv-k">${escapeHtml(k)}</div>
            <div class="kv-v">${escapeHtml(v)}</div>
          </div>`
        )
        .join("");
    } catch (err) {
      $("deviceBadge").textContent = "Offline";
      $("statusDot").style.background = "#ef4444";
      console.error(err);
    }
  }

  // ---- Summarization ----
  async function runSummarize() {
    const text = $("inputText").value.trim();
    if (!text) {
      toast("Please enter or upload some text first.", "error");
      return;
    }

    const modelId = $("modelSelect").value;
    const payload = {
      text,
      model_id: modelId,
      min_length: Number($("minLenRange").value),
      max_length: Number($("maxLenRange").value),
      num_beams: Number($("beamsRange").value),
      length_penalty: Number($("penaltyRange").value),
    };

    $("summarizeBtn").disabled = true;
    $("outputEmpty").classList.add("hidden");
    $("outputResult").classList.add("hidden");
    $("resultStats").classList.add("hidden");
    $("outputLoading").classList.remove("hidden");
    $("copyBtn").disabled = true;
    $("downloadBtn").disabled = true;

    const start = performance.now();
    const timer = setInterval(() => {
      const elapsed = ((performance.now() - start) / 1000).toFixed(1);
      $("loadingTimer").textContent = `Elapsed: ${elapsed}s`;
    }, 100);

    try {
      const res = await fetch("/api/summarize", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Summarization failed");
      showSummaryResult(data);
      loadHistory();
      loadModels();
      loadStatus();
      toast(`Summary generated in ${data.inference_time_sec}s`);
    } catch (err) {
      $("outputEmpty").classList.remove("hidden");
      toast(err.message, "error");
    } finally {
      clearInterval(timer);
      $("outputLoading").classList.add("hidden");
      $("summarizeBtn").disabled = false;
    }
  }

  function showSummaryResult(data) {
    state.currentSummary = data;
    $("outputEmpty").classList.add("hidden");
    $("outputResult").classList.remove("hidden");
    $("resultStats").classList.remove("hidden");
    $("summaryText").textContent = data.summary;
    $("outputModelBadge").textContent = (data.model_id || "").split("/").pop() || "AI";
    $("statCompression").textContent = `${data.compression_ratio_pct}%`;
    $("statWordsSaved").textContent = `${data.words_saved} words`;
    $("statTimeSaved").textContent = `${data.reading_time_saved_sec}s`;
    $("statInference").textContent = `${data.inference_time_sec}s (${data.device.toUpperCase()})`;
    $("copyBtn").disabled = false;
    $("downloadBtn").disabled = false;
  }

  $("summarizeBtn").addEventListener("click", runSummarize);

  $("copyBtn").addEventListener("click", async () => {
    if (!state.currentSummary) return;
    await navigator.clipboard.writeText(state.currentSummary.summary);
    toast("Summary copied to clipboard!");
  });

  $("downloadBtn").addEventListener("click", () => {
    if (!state.currentSummary) return;
    const content = `AI SUMMARY (${state.currentSummary.model_id})\nGenerated: ${state.currentSummary.timestamp || new Date().toISOString()}\nCompression: ${state.currentSummary.compression_ratio_pct}%\n\n${state.currentSummary.summary}\n`;
    const blob = new Blob([content], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `summary-${state.currentSummary.id || "export"}.txt`;
    a.click();
    URL.revokeObjectURL(url);
    toast("Summary exported as .txt");
  });

  // ---- History ----
  async function loadHistory() {
    try {
      const res = await fetch("/api/history");
      const data = await res.json();
      state.history = data.history || [];
      renderHistory();
      $("kpiTotalRuns").textContent = state.history.length;
      $("historyCountBadge").textContent = state.history.length;
    } catch (err) {
      console.error(err);
    }
  }

  function renderHistory() {
    const q = $("historySearch").value.trim().toLowerCase();
    const filtered = state.history.filter(
      (h) =>
        !q ||
        (h.summary || "").toLowerCase().includes(q) ||
        (h.input_preview || "").toLowerCase().includes(q)
    );
    if (!filtered.length) {
      $("historyList").innerHTML = `<div class="muted-placeholder">${
        q ? "No matching summaries found." : "No summaries yet. Your generated summaries will appear here automatically."
      }</div>`;
      return;
    }
    $("historyList").innerHTML = filtered
      .map(
        (h) => `
        <div class="history-item">
          <div class="history-content">
            <div class="history-summary">${escapeHtml(h.summary)}</div>
            <div class="history-meta">
              <span>${escapeHtml(h.timestamp)}</span>
              <span>·</span>
              <span>${escapeHtml((h.model_id || "").split("/").pop())}</span>
              <span>·</span>
              <span>${h.original_words} → ${h.summary_words} words (${h.compression_ratio_pct}% shorter)</span>
            </div>
          </div>
          <div class="history-btns">
            <button class="btn btn-ghost btn-sm" data-load="${escapeHtml(h.id)}">Load</button>
            <button class="btn btn-ghost btn-sm danger-hover" data-del="${escapeHtml(h.id)}">✕</button>
          </div>
        </div>`
      )
      .join("");

    $("historyList").querySelectorAll("[data-load]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const entry = state.history.find((x) => x.id === btn.dataset.load);
        if (entry) {
          $("inputText").value = entry.input_text || entry.input_preview || "";
          updateInputStats();
          showSummaryResult(entry);
          window.scrollTo({ top: 0, behavior: "smooth" });
        }
      });
    });

    $("historyList").querySelectorAll("[data-del]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        await fetch(`/api/history/${btn.dataset.del}`, { method: "DELETE" });
        loadHistory();
        toast("Removed from history");
      });
    });
  }

  $("historySearch").addEventListener("input", renderHistory);
  $("clearHistoryBtn").addEventListener("click", async () => {
    if (!state.history.length) return;
    await fetch("/api/history", { method: "DELETE" });
    loadHistory();
    toast("History cleared");
  });

  // ---- Dataset Explorer ----
  async function loadDataset(split = "test", offset = 0) {
    state.datasetSplit = split;
    state.datasetOffset = Math.max(0, offset);
    try {
      const res = await fetch(
        `/api/dataset/stats?split=${split}&offset=${state.datasetOffset}&limit=${state.datasetLimit}`
      );
      const data = await res.json();
      if (!data.available) {
        $("dsTotalBadge").textContent = "Not downloaded";
        $("kpiDatasetCount").textContent = "—";
        $("samplesGrid").innerHTML = `<div class="muted-placeholder">SAMSum dataset not ingested yet.</div>`;
        return;
      }

      state.datasetTotal = data.total;
      $("dsTotalBadge").textContent = `${data.total_records.toLocaleString()} records`;
      $("kpiDatasetCount").textContent = data.total_records.toLocaleString();

      const from = data.offset + 1;
      const to = Math.min(data.offset + data.samples.length, data.total);
      $("dsPageInfo").textContent = `${from}–${to} / ${data.total}`;
      $("dsPrevBtn").disabled = data.offset <= 0;
      $("dsNextBtn").disabled = to >= data.total;

      $("dsMiniStats").innerHTML = [
        ["Train Split", (data.splits.train || 0).toLocaleString()],
        ["Avg Dialogue", `${data.avg_dialogue_words} words`],
        ["Avg Summary", `${data.avg_summary_words} words`],
      ]
        .map(
          ([k, v]) => `
          <div class="stat-box">
            <span class="stat-k">${k}</span>
            <span class="stat-v">${v}</span>
          </div>`
        )
        .join("");

      renderDatasetChart(data.splits);

      $("samplesGrid").innerHTML = data.samples
        .map(
          (s) => `
          <div class="sample-card">
            <div class="sample-head">
              <span>#${s.index} · ID ${escapeHtml(s.id)}</span>
              <span>${s.dialogue_words} → ${s.summary_words} words</span>
            </div>
            <div class="sample-dialogue">${escapeHtml(s.dialogue)}</div>
            <div class="sample-ref"><strong>Reference Summary</strong>${escapeHtml(s.summary)}</div>
            <div class="sample-actions">
              <button class="btn btn-primary btn-sm" data-compare="${s.index}">Summarize &amp; Compare</button>
              <button class="btn btn-ghost btn-sm" data-send="${s.index}">Open in Studio</button>
            </div>
          </div>`
        )
        .join("");

      $("samplesGrid").querySelectorAll("[data-send]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const sample = data.samples.find((s) => s.index === Number(btn.dataset.send));
          if (sample) {
            $("inputText").value = sample.dialogue;
            updateInputStats();
            switchTab("studio");
            toast(`Loaded sample #${sample.index} in Studio`);
          }
        });
      });

      $("samplesGrid").querySelectorAll("[data-compare]").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const sample = data.samples.find((s) => s.index === Number(btn.dataset.compare));
          if (!sample) return;
          $("comparePanel").innerHTML = `<div class="loading-state"><div class="spinner"></div><p>Comparing AI summary against human reference...</p></div>`;
          try {
            const r = await fetch("/api/compare", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({
                text: sample.dialogue,
                reference_summary: sample.summary,
                model_id: $("modelSelect").value,
              }),
            });
            const out = await r.json();
            if (!r.ok) throw new Error(out.detail || "Comparison failed");
            $("comparePanel").innerHTML = `
              <div class="compare-scores">
                <div class="score-chip"><div class="lbl">ROUGE-1</div><div class="val">${(out.rouge.rouge1.fmeasure * 100).toFixed(1)}%</div></div>
                <div class="score-chip"><div class="lbl">ROUGE-2</div><div class="val">${(out.rouge.rouge2.fmeasure * 100).toFixed(1)}%</div></div>
                <div class="score-chip"><div class="lbl">ROUGE-L</div><div class="val">${(out.rouge.rougeL.fmeasure * 100).toFixed(1)}%</div></div>
                <div class="score-chip"><div class="lbl">Time</div><div class="val">${out.inference_time_sec}s</div></div>
              </div>
              <div class="compare-box"><strong>AI Generated (${escapeHtml(out.model_id.split("/").pop())})</strong>${escapeHtml(out.summary)}</div>
              <div class="compare-box"><strong>Ground Truth (Human Reference)</strong>${escapeHtml(out.reference_summary)}</div>
            `;
            toast("Live ROUGE comparison complete!");
          } catch (err) {
            $("comparePanel").innerHTML = `<div class="muted-placeholder">${escapeHtml(err.message)}</div>`;
            toast(err.message, "error");
          }
        });
      });
    } catch (err) {
      console.error(err);
    }
  }

  function renderDatasetChart(splits) {
    if (typeof Chart === "undefined") return;
    const isDark = document.documentElement.getAttribute("data-theme") === "dark";
    const textColor = isDark ? "#cbd5e1" : "#334155";
    const ctx = $("datasetChart").getContext("2d");
    if (state.datasetChart) state.datasetChart.destroy();
    state.datasetChart = new Chart(ctx, {
      type: "doughnut",
      data: {
        labels: ["Train", "Validation", "Test"],
        datasets: [
          {
            data: [splits.train || 0, splits.validation || 0, splits.test || 0],
            backgroundColor: ["#6366f1", "#06b6d4", "#10b981"],
            borderWidth: 0,
            hoverOffset: 6,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        cutout: "66%",
        plugins: {
          legend: { position: "bottom", labels: { color: textColor, padding: 14, font: { size: 12 } } },
        },
      },
    });
  }

  $("splitTabs").addEventListener("click", (e) => {
    const btn = e.target.closest(".seg-btn");
    if (!btn) return;
    document.querySelectorAll("#splitTabs .seg-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    loadDataset(btn.dataset.split, 0);
  });

  $("dsPrevBtn").addEventListener("click", () => loadDataset(state.datasetSplit, state.datasetOffset - state.datasetLimit));
  $("dsNextBtn").addEventListener("click", () => loadDataset(state.datasetSplit, state.datasetOffset + state.datasetLimit));
  $("refreshPipelineBtn").addEventListener("click", () => {
    loadStatus();
    toast("Pipeline status refreshed");
  });

  // ---- Evaluation & Metrics ----
  async function refreshMetrics() {
    try {
      const res = await fetch("/api/metrics");
      const data = await res.json();
      if (data.available && data.metrics) {
        const m = data.metrics;
        $("kpiRouge1").textContent = (m.rouge1 * 100).toFixed(1) + "%";
        $("metricR1").textContent = (m.rouge1 * 100).toFixed(2) + "%";
        $("metricR2").textContent = (m.rouge2 * 100).toFixed(2) + "%";
        $("metricRL").textContent = (m.rougeL * 100).toFixed(2) + "%";
        $("metricRLsum").textContent = (m.rougeLsum * 100).toFixed(2) + "%";
        $("metricMetaBadge").textContent = `${(m.model || "model").split("/").pop()} · n=${m.samples || "?"}`;
        renderRougeChart(m);
      } else {
        renderRougeChart({ rouge1: 0, rouge2: 0, rougeL: 0, rougeLsum: 0 });
      }
      if (data.eval_state?.running) startEvalPolling();
    } catch (err) {
      console.error(err);
    }
  }

  function renderRougeChart(m) {
    if (typeof Chart === "undefined") return;
    const isDark = document.documentElement.getAttribute("data-theme") === "dark";
    const textColor = isDark ? "#cbd5e1" : "#334155";
    const gridColor = isDark ? "rgba(148,163,184,0.12)" : "rgba(15,23,42,0.08)";
    const ctx = $("rougeChart").getContext("2d");
    if (state.rougeChart) state.rougeChart.destroy();
    state.rougeChart = new Chart(ctx, {
      type: "bar",
      data: {
        labels: ["ROUGE-1", "ROUGE-2", "ROUGE-L", "ROUGE-Lsum"],
        datasets: [
          {
            label: "F1 Score (%)",
            data: [
              +(m.rouge1 * 100).toFixed(2),
              +(m.rouge2 * 100).toFixed(2),
              +(m.rougeL * 100).toFixed(2),
              +(m.rougeLsum * 100).toFixed(2),
            ],
            backgroundColor: ["#6366f1", "#8b5cf6", "#06b6d4", "#10b981"],
            borderRadius: 9,
            maxBarThickness: 58,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: {
          y: {
            beginAtZero: true,
            max: 100,
            ticks: { color: textColor, callback: (v) => v + "%" },
            grid: { color: gridColor },
          },
          x: {
            ticks: { color: textColor, font: { weight: "600" } },
            grid: { display: false },
          },
        },
      },
    });
  }

  $("runEvalBtn").addEventListener("click", async () => {
    const model_id = $("evalModelSelect").value;
    const num_samples = Number($("evalSamplesRange").value);
    try {
      const res = await fetch("/api/evaluate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model_id, num_samples, batch_size: 2 }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Could not start evaluation");
      $("evalProgressWrap").classList.remove("hidden");
      $("runEvalBtn").disabled = true;
      startEvalPolling();
      toast(`Started ROUGE evaluation on ${num_samples} samples`);
    } catch (err) {
      toast(err.message, "error");
    }
  });

  function startEvalPolling() {
    if (state.evalPollTimer) clearInterval(state.evalPollTimer);
    $("evalProgressWrap").classList.remove("hidden");
    $("runEvalBtn").disabled = true;
    state.evalPollTimer = setInterval(async () => {
      const res = await fetch("/api/evaluate/status");
      const data = await res.json();
      const s = data.eval_state;
      const pct = s.total > 0 ? Math.round((s.progress / s.total) * 100) : 5;
      $("evalProgressFill").style.width = `${pct}%`;
      $("evalProgressText").textContent = s.error ? `Error: ${s.error}` : s.message;
      if (!s.running) {
        clearInterval(state.evalPollTimer);
        state.evalPollTimer = null;
        $("runEvalBtn").disabled = false;
        if (s.error) {
          toast(s.error, "error");
        } else {
          toast("Evaluation complete! Scores updated.");
          refreshMetrics();
          loadStatus();
        }
      }
    }, 1000);
  }

  // ---- Logs & Code Copy ----
  async function loadLogs() {
    try {
      const res = await fetch("/api/logs?lines=150");
      const data = await res.json();
      const lines = data.lines || [];
      $("logTerminal").textContent = lines.length ? lines.join("\n") : "No logs recorded yet.";
      $("logTerminal").scrollTop = $("logTerminal").scrollHeight;
    } catch (err) {
      $("logTerminal").textContent = "Failed to load logs.";
    }
  }

  $("refreshLogsBtn").addEventListener("click", () => {
    loadLogs();
    toast("Logs refreshed");
  });

  document.querySelectorAll(".copy-code-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const txt = $(btn.dataset.copy).textContent;
      await navigator.clipboard.writeText(txt);
      toast("Snippet copied!");
    });
  });

  // ---- Bootstrap ----
  async function init() {
    initTheme();
    updateInputStats();
    await Promise.all([loadModels(), loadPresets(), loadStatus(), loadHistory(), refreshMetrics(), loadDataset("test", 0)]);
  }

  init();
})();
