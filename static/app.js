const chatMessages = document.getElementById("chatMessages");
const welcomeCard = document.getElementById("welcomeCard");
const chatForm = document.getElementById("chatForm");
const chatInput = document.getElementById("chatInput");
const sendBtn = document.getElementById("sendBtn");
const clearChatBtn = document.getElementById("clearChatBtn");
const scrollBottomBtn = document.getElementById("scrollBottomBtn");

const engineStatusPill = document.getElementById("engineStatusPill");
const engineStatusText = document.getElementById("engineStatusText");
const gpuNameBadge = document.getElementById("gpuNameBadge");
const vramText = document.getElementById("vramText");
const vramBar = document.getElementById("vramBar");

const statDocs = document.getElementById("statDocs");
const statSamples = document.getElementById("statSamples");
const statSteps = document.getElementById("statSteps");
const statLoss = document.getElementById("statLoss");
const stepsMetricLabel = document.getElementById("stepsMetricLabel");
const lossMetricLabel = document.getElementById("lossMetricLabel");
const lossChartLabel = document.getElementById("lossChartLabel");
const untrainedBadge = document.getElementById("untrainedBadge");
const lossSparkline = document.getElementById("lossSparkline");

const autoLearnToggle = document.getElementById("autoLearnToggle");
const learnerActivity = document.getElementById("learnerActivity");
const processLearnerActivity = document.getElementById("processLearnerActivity");
const processLearnerHeartbeat = document.getElementById("processLearnerHeartbeat");
const processLearnerError = document.getElementById("processLearnerError");
const processControlPlane = document.getElementById("processControlPlane");
const processWorkers = document.getElementById("processWorkers");
const processTasks = document.getElementById("processTasks");
const processUpdatedAt = document.getElementById("processUpdatedAt");
const processCognition = document.getElementById("processCognition");
const processEventList = document.getElementById("processEventList");
const learnForm = document.getElementById("learnForm");
const learnInput = document.getElementById("learnInput");
const learnBtn = document.getElementById("learnBtn");
const trainNowBtn = document.getElementById("trainNowBtn");

const teachForm = document.getElementById("teachForm");
const teachPrompt = document.getElementById("teachPrompt");
const teachReply = document.getElementById("teachReply");
const teachBtn = document.getElementById("teachBtn");

const localFilesCountBadge = document.getElementById("localFilesCountBadge");
const allowedDirsList = document.getElementById("allowedDirsList");
const addDirForm = document.getElementById("addDirForm");
const addDirInput = document.getElementById("addDirInput");
const addDirBtn = document.getElementById("addDirBtn");
const scanLocalBtn = document.getElementById("scanLocalBtn");

const logsList = document.getElementById("logsList");
const upgradesList = document.getElementById("upgradesList");
const docsList = document.getElementById("docsList");
const queueList = document.getElementById("queueList");
const analysisList = document.getElementById("analysisList");

const skillsCountBadge = document.getElementById("skillsCountBadge");
const healStatusBox = document.getElementById("healStatusBox");
const selfHealBtn = document.getElementById("selfHealBtn");
const hotRestartBtn = document.getElementById("hotRestartBtn");
const selfUpgradeForm = document.getElementById("selfUpgradeForm");
const selfUpgradeInput = document.getElementById("selfUpgradeInput");
const selfUpgradeBtn = document.getElementById("selfUpgradeBtn");
const codeFileSelect = document.getElementById("codeFileSelect");
const loadCodeFileBtn = document.getElementById("loadCodeFileBtn");
const codeEditorArea = document.getElementById("codeEditorArea");
const applyPatchBtn = document.getElementById("applyPatchBtn");

let chatHistory = [];
let isStreaming = false;
let knownFrontendVersion = null;
let knownBootId = null;
let pendingFrontendReload = false;

function persistChatSession() {
  try {
    sessionStorage.setItem("ownai_chat_history", JSON.stringify(chatHistory));
  } catch (_e) {}
}

function stripThinkingTags(rawText) {
  if (!rawText) return "";
  let cleaned = String(rawText);
  if (/<\s*\/think\s*>/i.test(cleaned)) {
    cleaned = cleaned.replace(/^[\s\S]*?<\s*\/think\s*>\s*/i, "");
  }
  cleaned = cleaned.replace(/<\s*think\s*>[\s\S]*?(?:<\s*\/think\s*>|$)\s*/gi, "");
  return cleaned;
}

function restoreChatSession() {
  try {
    const saved = sessionStorage.getItem("ownai_chat_history");
    if (!saved) return;
    const parsed = JSON.parse(saved);
    if (Array.isArray(parsed) && parsed.length > 0) {
      chatHistory = parsed.map((turn) => ({
        role: turn.role,
        content: turn.role === "assistant" ? stripThinkingTags(turn.content).trim() : turn.content,
      })).filter((turn) => turn && (turn.role === "user" || turn.role === "assistant") && turn.content);
      persistChatSession();
      chatHistory.forEach((turn) => {
        appendMessage(turn.role, turn.content);
      });
    }
  } catch (_e) {}
}

// Tabs switching
document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-pane").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(btn.dataset.tab).classList.add("active");
  });
});

// Starter prompt chips
document.querySelectorAll(".chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    chatInput.value = chip.dataset.prompt;
    chatForm.requestSubmit();
  });
});

// Auto-resize textarea & Enter to send
chatInput.addEventListener("input", () => {
  chatInput.style.height = "auto";
  chatInput.style.height = Math.min(chatInput.scrollHeight, 140) + "px";
});

chatInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    chatForm.requestSubmit();
  }
});

clearChatBtn.addEventListener("click", async () => {
  chatHistory = [];
  try {
    sessionStorage.removeItem("ownai_chat_history");
    fetch("/api/chat/clear", { method: "POST" }).catch(() => {});
  } catch (_e) {}
  chatMessages.innerHTML = "";
  if (welcomeCard) {
    chatMessages.appendChild(welcomeCard);
    welcomeCard.style.display = "block";
  }
});

function isNearBottom() {
  const threshold = 90;
  return (
    chatMessages.scrollHeight - chatMessages.scrollTop - chatMessages.clientHeight <=
    threshold
  );
}

function scrollToBottom(force = false) {
  if (force || isNearBottom()) {
    chatMessages.scrollTop = chatMessages.scrollHeight;
    if (scrollBottomBtn) scrollBottomBtn.hidden = true;
  }
}

chatMessages.addEventListener("scroll", () => {
  if (scrollBottomBtn) {
    scrollBottomBtn.hidden = isNearBottom();
  }
});

if (scrollBottomBtn) {
  scrollBottomBtn.addEventListener("click", () => {
    scrollToBottom(true);
    chatInput.focus();
  });
}

function renderBubbleRichText(bubble, text) {
  bubble.innerHTML = "";
  const cleanText = stripThinkingTags(text);
  const imgRegex = /!\[([^\]]*)\]\((\/static\/captures\/[A-Za-z0-9_.\-]+)\)/g;
  let lastIndex = 0;
  let match;

  while ((match = imgRegex.exec(cleanText)) !== null) {
    if (match.index > lastIndex) {
      bubble.appendChild(document.createTextNode(cleanText.slice(lastIndex, match.index)));
    }
    const img = document.createElement("img");
    img.className = "chat-inline-img";
    img.alt = match[1] || "Capture";
    img.src = match[2];
    bubble.appendChild(img);
    lastIndex = imgRegex.lastIndex;
  }

  if (lastIndex < cleanText.length) {
    bubble.appendChild(document.createTextNode(cleanText.slice(lastIndex)));
  }
}

function appendMessage(role, text = "") {
  if (welcomeCard) {
    welcomeCard.style.display = "none";
  }
  const row = document.createElement("div");
  row.className = `msg-row ${role}`;

  const bubble = document.createElement("div");
  bubble.className = "msg-bubble";
  renderBubbleRichText(bubble, text);

  const meta = document.createElement("div");
  meta.className = "msg-meta";

  row.appendChild(bubble);
  row.appendChild(meta);
  chatMessages.appendChild(row);
  scrollToBottom(true);
  return { bubble, meta };
}

chatForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  if (isStreaming) return;

  const message = chatInput.value.trim();
  if (!message) return;

  chatInput.value = "";
  chatInput.style.height = "auto";
  appendMessage("user", message);

  const { bubble, meta } = appendMessage("assistant", "...");
  isStreaming = true;
  sendBtn.disabled = true;

  let fullReply = "";
  try {
    const resp = await fetch("/api/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        message,
        history: chatHistory,
        auto_discover: true,
      }),
    });

    if (!resp.ok) {
      throw new Error(`HTTP ${resp.status}`);
    }

    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const parts = buffer.split("\n\n");
      buffer = parts.pop() || "";

      for (const part of parts) {
        const line = part.trim();
        if (!line.startsWith("data:")) continue;
        const payload = JSON.parse(line.slice(5).trim());

        if (payload.type === "meta") {
          const seenUrls = new Set();
          (payload.sources || []).forEach((src) => {
            if (seenUrls.has(src.url)) return;
            seenUrls.add(src.url);
            if (src.url.startsWith("http")) {
              const a = document.createElement("a");
              a.className = "source-pill";
              a.href = src.url;
              a.target = "_blank";
              a.rel = "noopener noreferrer";
              a.textContent = `Web: ${src.title}`;
              meta.appendChild(a);
            } else if (src.url.startsWith("local://") || src.url.startsWith("file:///")) {
              const span = document.createElement("span");
              span.className = "local-pill";
              span.title = src.section || src.url;
              span.textContent = src.title;
              meta.appendChild(span);
            } else if (src.url.startsWith("skill://")) {
              const span = document.createElement("span");
              span.className = "skill-pill";
              span.textContent = src.title;
              meta.appendChild(span);
            }
          });
          if (payload.queued_topic) {
            const span = document.createElement("span");
            span.className = "curiosity-pill";
            span.textContent = `Queued to learn: "${payload.queued_topic}"`;
            meta.appendChild(span);
          }
        } else if (payload.type === "token") {
          fullReply += payload.text;
          renderBubbleRichText(bubble, fullReply);
          scrollToBottom(false);
        } else if (payload.type === "error") {
          bubble.textContent = `Error: ${payload.message}`;
        }
      }
    }

    const cleanReply = stripThinkingTags(fullReply).trim();
    if (cleanReply) {
      chatHistory.push({ role: "user", content: message });
      chatHistory.push({ role: "assistant", content: cleanReply });
      if (chatHistory.length > 16) {
        chatHistory = chatHistory.slice(-16);
      }
      persistChatSession();
    }
  } catch (err) {
    bubble.textContent = `Connection error: ${err.message}`;
  } finally {
    isStreaming = false;
    sendBtn.disabled = false;
    if (pendingFrontendReload) {
      persistChatSession();
      window.location.reload();
      return;
    }
    chatInput.focus();
    refreshStatus();
  }
});

// Learn topic/URL immediately
learnForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const topic = learnInput.value.trim();
  if (!topic) return;

  learnBtn.disabled = true;
  learnBtn.textContent = "Learning...";
  learnerActivity.textContent = `Harvesting & training: ${topic}...`;

  try {
    await fetch("/api/learn", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ topic_or_url: topic, train_now: true }),
    });
    learnInput.value = "";
  } finally {
    learnBtn.disabled = false;
    learnBtn.textContent = "Learn";
    refreshStatus();
  }
});

// Manual GPU training trigger
trainNowBtn.addEventListener("click", async () => {
  trainNowBtn.disabled = true;
  trainNowBtn.textContent = "Training on GPU...";
  try {
    await fetch("/api/train", { method: "POST" });
  } finally {
    trainNowBtn.disabled = false;
    trainNowBtn.textContent = "Train GPU Weights Now";
    refreshStatus();
  }
});

// Toggle autonomous learning
autoLearnToggle.addEventListener("change", async () => {
  await fetch("/api/autolearn/toggle", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ enabled: autoLearnToggle.checked }),
  });
  refreshStatus();
});

// Direct teach form
teachForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const prompt = teachPrompt.value.trim();
  const reply = teachReply.value.trim();
  if (!prompt || !reply) return;

  teachBtn.disabled = true;
  teachBtn.textContent = "Training into GPU...";
  try {
    await fetch("/api/teach", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt, reply, train_now: true }),
    });
    teachPrompt.value = "";
    teachReply.value = "";
  } finally {
    teachBtn.disabled = false;
    teachBtn.textContent = "Save & Train Into GPU";
    refreshStatus();
  }
});

// Add local directory access
if (addDirForm) {
  addDirForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const folderPath = addDirInput.value.trim();
    if (!folderPath) return;

    addDirBtn.disabled = true;
    addDirBtn.textContent = "Adding...";
    try {
      const resp = await fetch("/api/local/dirs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ path: folderPath, train_now: false }),
      });
      if (!resp.ok) {
        const errData = await resp.json().catch(() => ({}));
        alert(errData.detail || "Could not access that local directory.");
      } else {
        addDirInput.value = "";
      }
    } finally {
      addDirBtn.disabled = false;
      addDirBtn.textContent = "Add";
      refreshStatus();
    }
  });
}

// Re-scan local files & train GPU weights on local directory
if (scanLocalBtn) {
  scanLocalBtn.addEventListener("click", async () => {
    scanLocalBtn.disabled = true;
    scanLocalBtn.textContent = "Scanning & Training on GPU...";
    try {
      await fetch("/api/local/scan", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ train_now: true }),
      });
    } finally {
      scanLocalBtn.disabled = false;
      scanLocalBtn.textContent = "Re-Scan & Train on Local Files";
      refreshStatus();
    }
  });
}

// Self-Heal Diagnostic Sweep
if (selfHealBtn) {
  selfHealBtn.addEventListener("click", async () => {
    selfHealBtn.disabled = true;
    selfHealBtn.textContent = "Healing...";
    healStatusBox.textContent = "Running 5-subsystem self-diagnostics & auto-repair...";
    try {
      const resp = await fetch("/api/self/heal", { method: "POST" });
      const data = await resp.json();
      healStatusBox.textContent = data.summary || "Self-heal complete.";
    } catch (err) {
      healStatusBox.textContent = `Self-heal error: ${err.message}`;
    } finally {
      selfHealBtn.disabled = false;
      selfHealBtn.textContent = "Self-Heal Now";
      refreshStatus();
    }
  });
}

// Hot-restart server via start.bat supervisor
if (hotRestartBtn) {
  hotRestartBtn.addEventListener("click", async () => {
    hotRestartBtn.disabled = true;
    healStatusBox.textContent = "Hot-restarting server (exit code 42)...";
    try {
      await fetch("/api/self/restart", { method: "POST" });
    } catch (_e) {}
    setTimeout(() => {
      hotRestartBtn.disabled = false;
      refreshStatus();
    }, 3000);
  });
}

// Autonomous AI Self-Upgrade
if (selfUpgradeForm) {
  selfUpgradeForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const goal = selfUpgradeInput.value.trim();
    if (!goal) return;

    selfUpgradeBtn.disabled = true;
    selfUpgradeBtn.textContent = "Coding...";
    healStatusBox.textContent = `Synthesizing & verifying upgrade: ${goal}...`;

    try {
      const resp = await fetch("/api/self/upgrade", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ goal }),
      });
      const data = await resp.json();
      if (!resp.ok) {
        healStatusBox.textContent = `Protected rollback: ${data.detail || "Rejected"}`;
      } else {
        healStatusBox.textContent = `Installed & hot-loaded: ${data.file}`;
        selfUpgradeInput.value = "";
      }
    } catch (err) {
      healStatusBox.textContent = `Upgrade error: ${err.message}`;
    } finally {
      selfUpgradeBtn.disabled = false;
      selfUpgradeBtn.textContent = "Upgrade";
      refreshStatus();
    }
  });
}

// Codebase Inspector & Transactional Self-Patcher
if (loadCodeFileBtn) {
  loadCodeFileBtn.addEventListener("click", async () => {
    const targetPath = codeFileSelect.value;
    if (!targetPath) return;
    const resp = await fetch(`/api/self/file?path=${encodeURIComponent(targetPath)}`);
    if (resp.ok) {
      const data = await resp.json();
      codeEditorArea.value = data.content;
    }
  });
}

if (applyPatchBtn) {
  applyPatchBtn.addEventListener("click", async () => {
    const relPath = codeFileSelect.value;
    const newContent = codeEditorArea.value;
    if (!relPath || !newContent.trim()) return;

    applyPatchBtn.disabled = true;
    applyPatchBtn.textContent = "Verifying AST & Applying...";
    try {
      const resp = await fetch("/api/self/patch", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          rel_path: relPath,
          new_content: newContent,
          reason: `Verified live patch to ${relPath}`,
        }),
      });
      const data = await resp.json();
      if (!resp.ok) {
        healStatusBox.textContent = `Auto-healed rollback: ${data.detail}`;
      } else {
        healStatusBox.textContent = data.requires_restart
          ? `Patched ${relPath} (click Hot-Restart to reload core module)`
          : `Patched & hot-loaded ${relPath}`;
      }
    } finally {
      applyPatchBtn.disabled = false;
      applyPatchBtn.textContent = "Verify AST & Apply Patch";
      refreshStatus();
    }
  });
}

async function rollbackUpgrade(upgradeId) {
  await fetch("/api/self/rollback", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ upgrade_id: upgradeId }),
  });
  healStatusBox.textContent = `Rolled back upgrade #${upgradeId} to healthy backup.`;
  refreshStatus();
}

function renderSparkline(runs, trainingSupported = true, knowledge = null) {
  lossSparkline.innerHTML = "";
  if (trainingSupported === false) {
    const ns = "http://www.w3.org/2000/svg";
    const docs = knowledge ? knowledge.documents_learned : 0;
    const passages = knowledge ? knowledge.passages_indexed : 0;
    const samples = knowledge ? knowledge.total_training_samples : 0;
    const values = [docs, passages, samples].map(Number);
    const max = Math.max(...values, 1);
    values.forEach((value, index) => {
      const bar = document.createElementNS(ns, "rect");
      const height = 5 + (value / max) * 34;
      bar.setAttribute("x", String(38 + index * 76));
      bar.setAttribute("y", String(46 - height));
      bar.setAttribute("width", "38");
      bar.setAttribute("height", String(height));
      bar.setAttribute("rx", "4");
      bar.setAttribute("fill", index === 0 ? "#6e7cff" : index === 1 ? "#34d399" : "#f59e0b");
      lossSparkline.appendChild(bar);
    });
    const labels = ["Docs", "Passages", "Pairs"];
    labels.forEach((label, index) => {
      const text = document.createElementNS(ns, "text");
      text.setAttribute("x", String(57 + index * 76));
      text.setAttribute("y", "47");
      text.setAttribute("text-anchor", "middle");
      text.setAttribute("fill", "#929bab");
      text.setAttribute("font-size", "8");
      text.textContent = label;
      lossSparkline.appendChild(text);
    });
    return;
  }
  if (!runs || runs.length === 0) {
    lossSparkline.innerHTML =
      '<text x="130" y="27" text-anchor="middle" fill="#929bab" font-size="10">No LoRA runs in this backend</text>';
    return;
  }

  const ordered = [...runs].reverse();
  const points = [];
  ordered.forEach((r) => {
    points.push(r.start_loss);
    points.push(r.end_loss);
  });
  if (points.length < 2) return;

  const minVal = Math.min(...points);
  const maxVal = Math.max(...points);
  const span = Math.max(maxVal - minVal, 0.05);

  const coords = points.map((val, idx) => {
    const x = (idx / (points.length - 1)) * 252 + 4;
    const y = 42 - ((val - minVal) / span) * 36;
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  });

  const poly = document.createElementNS("http://www.w3.org/2000/svg", "polyline");
  poly.setAttribute("fill", "none");
  poly.setAttribute("stroke", "#10b981");
  poly.setAttribute("stroke-width", "2.2");
  poly.setAttribute("points", coords.join(" "));
  lossSparkline.appendChild(poly);
}

async function refreshStatus() {
  try {
    const resp = await fetch("/api/status");
    if (!resp.ok) return;
    const data = await resp.json();
    const hw = data.hardware;
    const lr = data.learner;
    const kn = data.knowledge;
    const loc = data.local;
    const si = data.self_improver;
    const reloadInfo = data.live_reload;

    if (reloadInfo) {
      // 1. Auto-refresh browser when static HTML/CSS/JS changes on disk
      if (
        knownFrontendVersion !== null &&
        reloadInfo.frontend_version !== knownFrontendVersion
      ) {
        if (isStreaming) {
          pendingFrontendReload = true;
        } else {
          persistChatSession();
          window.location.reload();
          return;
        }
      }
      knownFrontendVersion = reloadInfo.frontend_version;

      // 2. Notify smoothly when backend Python server auto-restarted
      if (knownBootId !== null && reloadInfo.boot_id !== knownBootId) {
        knownBootId = reloadInfo.boot_id;
        if (healStatusBox) {
          healStatusBox.textContent = "Backend code auto-reloaded cleanly!";
        }
      } else {
        knownBootId = reloadInfo.boot_id;
      }

      if (reloadInfo.pending_syntax_warning && healStatusBox) {
        healStatusBox.textContent = `Auto-reload waiting for syntax fix: ${reloadInfo.pending_syntax_warning}`;
      }
    }

    if (loc && localFilesCountBadge && allowedDirsList) {
      localFilesCountBadge.textContent = `${loc.visible_files_count} files`;
      allowedDirsList.innerHTML = "";
      (loc.allowed_dirs || []).forEach((dirPath) => {
        const li = document.createElement("li");
        li.className = "dir-item";
        li.textContent = dirPath;
        allowedDirsList.appendChild(li);
      });

      if (codeFileSelect && codeFileSelect.options.length === 0 && loc.sample_files) {
        loc.sample_files
          .filter((f) => f !== "ai_engine/self_improver.py" && f !== "start.bat")
          .forEach((f) => {
            const opt = document.createElement("option");
            opt.value = f;
            opt.textContent = f;
            codeFileSelect.appendChild(opt);
          });
      }
    }

    if (si && skillsCountBadge && upgradesList) {
      const skills = si.skills || [];
      skillsCountBadge.textContent = `${skills.length} skill${skills.length === 1 ? "" : "s"}`;
      upgradesList.innerHTML = "";

      skills.forEach((sk) => {
        const li = document.createElement("li");
        li.className = "feed-item";
        li.textContent = `Active Skill: ${sk.name} — ${sk.description}`;
        const sub = document.createElement("span");
        sub.className = "feed-sub";
        sub.textContent = sk.file;
        li.appendChild(sub);
        upgradesList.appendChild(li);
      });

      (si.recent_upgrades || []).forEach((up) => {
        const li = document.createElement("li");
        li.className = "feed-item";
        const statusTag = up.rolled_back ? " [ROLLED BACK]" : "";
        li.textContent = `#${up.id} ${up.file}${statusTag} — ${up.reason}`;

        if (up.diff) {
          const pre = document.createElement("div");
          pre.className = "diff-preview";
          pre.textContent = up.diff;
          li.appendChild(pre);
        }

        if (!up.rolled_back) {
          const btn = document.createElement("button");
          btn.className = "rollback-btn";
          btn.textContent = "Rollback Upgrade";
          btn.addEventListener("click", () => rollbackUpgrade(up.id));
          li.appendChild(btn);
        }
        upgradesList.appendChild(li);
      });
    }

    gpuNameBadge.textContent = hw.gpu_name;
    engineStatusText.textContent = `${hw.gpu_name} • ${hw.status_text}`;
    engineStatusPill.classList.toggle("training", Boolean(hw.is_training));

    if (hw.vram_total_mb > 0) {
      const used = Math.max(hw.vram_allocated_mb, hw.vram_reserved_mb);
      const pct = Math.min(100, (used / hw.vram_total_mb) * 100);
      vramText.textContent = `${Math.round(used)} / ${Math.round(hw.vram_total_mb)} MB`;
      vramBar.style.width = `${pct.toFixed(1)}%`;
    } else {
      vramText.textContent = "CPU Mode";
      vramBar.style.width = "0%";
    }

    statDocs.textContent = kn.documents_learned;
    statSamples.textContent = kn.total_training_samples;
    if (hw.training_supported === false) {
      if (stepsMetricLabel) stepsMetricLabel.textContent = "Docs Ingested";
      if (lossMetricLabel) lossMetricLabel.textContent = "Knowledge Pairs";
      if (lossChartLabel) lossChartLabel.textContent = "Ollama Knowledge Activity";
      statSteps.textContent = kn.documents_learned;
      statLoss.textContent = kn.total_training_samples;
      untrainedBadge.textContent =
        `${kn.passages_indexed} passages • ${kn.untrained_samples} pending samples`;
    } else {
      if (stepsMetricLabel) stepsMetricLabel.textContent = "GPU Steps";
      if (lossMetricLabel) lossMetricLabel.textContent = "Latest Loss";
      if (lossChartLabel) lossChartLabel.textContent = "Continual LoRA Training Loss";
      statSteps.textContent = hw.total_train_steps;
      statLoss.textContent = hw.last_loss !== null ? hw.last_loss.toFixed(3) : "—";
      untrainedBadge.textContent = `${kn.untrained_samples} buffered for GPU`;
    }

    autoLearnToggle.checked = lr.enabled;
    learnerActivity.textContent = lr.current_activity;

    if (processLearnerActivity) {
      processLearnerActivity.textContent = lr.current_activity || "Idle";
    }
    if (processLearnerHeartbeat) {
      processLearnerHeartbeat.textContent =
        lr.heartbeat_age_sec !== undefined
          ? `${lr.heartbeat_age_sec.toFixed(1)}s ago`
          : "Unknown";
    }
    if (processLearnerError) {
      processLearnerError.textContent = lr.last_error || "None";
    }

    const cp = data.control_plane;
    if (processControlPlane) {
      processControlPlane.textContent = cp && cp.active ? "Active" : "Inactive";
    }
    if (processWorkers) {
      processWorkers.textContent = cp
        ? `${cp.alive_workers} / ${cp.workers}`
        : "0 / 0";
    }
    if (processTasks) {
      processTasks.textContent = cp
        ? `${cp.queued_tasks} queued • ${cp.completed} done • ${cp.failed} failed`
        : "0 queued • 0 done";
    }
    if (processEventList) {
      const events = cp && Array.isArray(cp.recent_events) ? cp.recent_events : [];
      processEventList.innerHTML = "";
      if (events.length === 0) {
        const li = document.createElement("li");
        li.textContent = lr.current_activity || "Waiting for model activity...";
        processEventList.appendChild(li);
      } else {
        events.slice(-8).reverse().forEach((item) => {
          const li = document.createElement("li");
          const tm = document.createElement("time");
          tm.textContent = item.time || "";
          li.appendChild(tm);
          li.appendChild(document.createTextNode(" " + (item.event || "")));
          processEventList.appendChild(li);
        });
      }
    }
    if (processCognition) {
      const cognition = data.human_cognition;
      processCognition.textContent = cognition
        ? `${cognition.episodes} episodes • ${cognition.goals.length} planning goals • ${cognition.reflections.length} reflections`
        : "Cognition state unavailable";
    }
    if (processUpdatedAt) {
      processUpdatedAt.textContent = `Updated ${new Date().toLocaleTimeString([], {
        hour: "2-digit",
        minute: "2-digit",
        second: "2-digit",
      })}`;
    }

    renderSparkline(kn.recent_training_runs, hw.training_supported !== false, kn);

    // Activity logs
    logsList.innerHTML = "";
    (kn.recent_logs || []).forEach((item) => {
      const li = document.createElement("li");
      li.className = "feed-item";
      li.textContent = item.message;
      const sub = document.createElement("span");
      sub.className = "feed-sub";
      sub.textContent = `${item.kind.toUpperCase()} • ${item.created_at.replace("T", " ").replace("Z", " UTC")}`;
      li.appendChild(sub);
      logsList.appendChild(li);
    });

    // Learned web pages
    docsList.innerHTML = "";
    (kn.recent_documents || []).forEach((doc) => {
      const li = document.createElement("li");
      li.className = "feed-item";
      if (doc.url && doc.url.startsWith("http")) {
        const a = document.createElement("a");
        a.href = doc.url;
        a.target = "_blank";
        a.rel = "noopener noreferrer";
        a.textContent = doc.title;
        li.appendChild(a);
      } else {
        li.textContent = doc.title;
      }
      const sub = document.createElement("span");
      sub.className = "feed-sub";
      sub.textContent = `${doc.source} • Topic: ${doc.topic}`;
      li.appendChild(sub);
      docsList.appendChild(li);
    });

    // Queue
    queueList.innerHTML = "";
    (kn.upcoming_topics || []).forEach((q) => {
      const li = document.createElement("li");
      li.className = "feed-item";
      li.textContent = q.topic;
      const sub = document.createElement("span");
      sub.className = "feed-sub";
      sub.textContent = `Priority ${q.priority}`;
      li.appendChild(sub);
      queueList.appendChild(li);
    });

    if (analysisList) {
      analysisList.innerHTML = "";
      (data.analysis_journal || []).forEach((entry) => {
        const li = document.createElement("li");
        li.className = "feed-item";
        const strong = document.createElement("strong");
        strong.textContent = entry.subject || "Topic";
        li.appendChild(strong);
        li.appendChild(document.createTextNode(` — ${entry.decision || ""}`));
        const sub = document.createElement("span");
        sub.className = "feed-sub";
        sub.textContent =
          `${entry.question} • confidence ${Math.round((entry.confidence || 0) * 100)}% • ` +
          `${(entry.created_at || "").replace("T", " ").replace("Z", " UTC")}`;
        li.appendChild(sub);
        analysisList.appendChild(li);
      });
    }
  } catch (_e) {
    engineStatusText.textContent = "Reloading updated code...";
  }
}

restoreChatSession();
refreshStatus();
setInterval(refreshStatus, 2000);
