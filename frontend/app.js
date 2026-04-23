const $ = (sel) => document.querySelector(sel);

const state = { refFilename: null, selectedVoice: null, generating: false };

const uploadArea = $("#uploadArea");
const audioFileInput = $("#audioFile");
const uploadLabel = $("#uploadLabel");
const refPlayer = $("#refPlayer");
const refAudio = $("#refAudio");
const refName = $("#refName");
const saveVoiceRow = $("#saveVoiceRow");
const voiceNameInput = $("#voiceNameInput");
const saveVoiceBtn = $("#saveVoiceBtn");
const savedVoicesEl = $("#savedVoices");
const textInput = $("#textInput");
const charCount = $("#charCount");
const charWarning = $("#charWarning");
const exaggeration = $("#exaggeration");
const cfgWeight = $("#cfgWeight");
const temperature = $("#temperature");
const langSelect = $("#langSelect");
const exagVal = $("#exagVal");
const cfgVal = $("#cfgVal");
const tempVal = $("#tempVal");
const generateBtn = $("#generateBtn");
const btnText = $("#btnText");
const btnSpinner = $("#btnSpinner");
const resultArea = $("#resultArea");
const resultAudio = $("#resultAudio");
const downloadBtn = $("#downloadBtn");
const deleteBtn = $("#deleteBtn");
const genTime = $("#genTime");
const errorArea = $("#errorArea");
const errorMsg = $("#errorMsg");
const progressContainer = $("#progressContainer");
const progressFill = $("#progressFill");
const progressText = $("#progressText");
const historyList = $("#historyList");
const historyBadge = $("#historyBadge");
const advToggle = $("#advToggle");
const advPanel = $("#advPanel");
const rightPanel = $("#rightPanel");
const customEffectsPanel = $("#customEffectsPanel");

let activeEffectsPreset = "none";

function togglePanel(which) {
    if (which === "history") rightPanel.classList.toggle("collapsed-mobile");
}

function loadSettings() {
    try {
        const s = JSON.parse(localStorage.getItem("vc_settings") || "{}");
        if (s.exaggeration != null) { exaggeration.value = s.exaggeration; exagVal.textContent = s.exaggeration; }
        if (s.cfgWeight != null) { cfgWeight.value = s.cfgWeight; cfgVal.textContent = s.cfgWeight; }
        if (s.temperature != null) { temperature.value = s.temperature; tempVal.textContent = s.temperature; }
        if (s.language) langSelect.value = s.language;
    } catch {}
}

function saveSettings() {
    localStorage.setItem("vc_settings", JSON.stringify({
        exaggeration: exaggeration.value, cfgWeight: cfgWeight.value,
        temperature: temperature.value, language: langSelect.value,
    }));
}

function loadHistory() {
    try { return JSON.parse(localStorage.getItem("vc_history") || "[]"); } catch { return []; }
}

function saveToHistory(filename, url, text) {
    const h = loadHistory();
    h.unshift({ filename, url, text: text.substring(0, 60), time: new Date().toLocaleString() });
    if (h.length > 10) h.length = 10;
    localStorage.setItem("vc_history", JSON.stringify(h));
    renderHistory();
}

function renderHistory() {
    const h = loadHistory();
    historyBadge.textContent = h.length;
    historyBadge.classList.toggle("hidden", !h.length);
    if (!h.length) { historyList.innerHTML = '<div class="empty-msg">No history yet</div>'; return; }
    historyList.innerHTML = h.map((item, i) => `
        <div class="history-item">
            <span class="history-text">${item.text}...</span>
            <span class="history-time">${item.time}</span>
            <audio controls src="${item.url}" class="history-audio"></audio>
            <div class="history-item-actions"><button class="btn-xs danger" onclick="deleteHistoryItem(${i},'${item.filename}')">Delete</button></div>
        </div>
    `).join("");
}

async function deleteOutput(filename) {
    try { await fetch(`/api/outputs/${filename}`, { method: "DELETE" }); } catch {}
}

function deleteHistoryItem(index, filename) {
    const h = loadHistory();
    if (h[index]) deleteOutput(filename);
    h.splice(index, 1);
    localStorage.setItem("vc_history", JSON.stringify(h));
    renderHistory();
}

function clearHistory() {
    localStorage.removeItem("vc_history");
    renderHistory();
}

async function loadVoices() {
    try {
        const resp = await fetch("/api/voices");
        const voices = await resp.json();
        if (!voices.length) {
            savedVoicesEl.innerHTML = '<div class="empty-msg">No saved voices. Upload audio & save it.</div>';
            return;
        }
        savedVoicesEl.innerHTML = voices.map(v => `
            <div class="voice-item ${state.selectedVoice === v.id ? 'active' : ''}" onclick="selectVoice('${v.id}','${v.name}')">
                <div class="voice-name">${v.name}</div>
                <div class="voice-actions">
                    <button class="btn-xs danger" onclick="event.stopPropagation();deleteVoice('${v.id}')">Delete</button>
                </div>
            </div>
        `).join("");
    } catch { savedVoicesEl.innerHTML = '<div class="empty-msg">Error loading voices</div>'; }
}

async function selectVoice(id, name) {
    document.querySelectorAll(".voice-item").forEach(el => el.classList.remove("active"));
    event.currentTarget.classList.add("active");
    state.selectedVoice = id;
    state.refFilename = id;
    refName.textContent = name;
    refPlayer.classList.add("hidden");
    saveVoiceRow.classList.add("hidden");
    updateGenerateBtn();
}

async function deleteVoice(id) {
    try { await fetch(`/api/voices/${id}`, { method: "DELETE" }); } catch {}
    if (state.selectedVoice === id) { state.selectedVoice = null; state.refFilename = null; updateGenerateBtn(); }
    loadVoices();
}

saveVoiceBtn.addEventListener("click", async () => {
    const name = voiceNameInput.value.trim();
    if (!name || !state.refFilename) return;
    saveVoiceBtn.textContent = "...";
    try {
        const formData = new FormData();
        formData.append("name", name);
        formData.append("filename", state.refFilename);
        const resp = await fetch("/api/voices", { method: "POST", body: formData });
        const data = await resp.json();
        if (!resp.ok) throw new Error(data.detail || "Failed");
        voiceNameInput.value = "";
        loadVoices();
    } catch (err) { alert(err.message); }
    saveVoiceBtn.textContent = "Save";
});

function showError(msg) { errorMsg.textContent = msg; errorArea.classList.remove("hidden"); }
function hideError() { errorArea.classList.add("hidden"); }
function updateGenerateBtn() { generateBtn.disabled = !state.refFilename || !textInput.value.trim(); }

advToggle.addEventListener("click", () => {
    const open = advPanel.classList.toggle("hidden");
    advToggle.textContent = open ? "Settings ▾" : "Settings ▴";
    advToggle.classList.toggle("open", !open);
});

uploadArea.addEventListener("click", () => audioFileInput.click());
uploadArea.addEventListener("dragover", (e) => { e.preventDefault(); uploadArea.classList.add("drag-over"); });
uploadArea.addEventListener("dragleave", () => uploadArea.classList.remove("drag-over"));
uploadArea.addEventListener("drop", (e) => { e.preventDefault(); uploadArea.classList.remove("drag-over"); if (e.dataTransfer.files.length) handleFile(e.dataTransfer.files[0]); });
audioFileInput.addEventListener("change", () => { if (audioFileInput.files.length) handleFile(audioFileInput.files[0]); });

async function handleFile(file) {
    hideError();
    uploadLabel.textContent = "Uploading...";
    document.querySelectorAll(".voice-item").forEach(el => el.classList.remove("active"));
    state.selectedVoice = null;
    const formData = new FormData();
    formData.append("audio", file);
    try {
        const resp = await fetch("/api/upload-reference", { method: "POST", body: formData });
        const data = await resp.json();
        if (!resp.ok) throw new Error(data.detail || "Upload failed");
        state.refFilename = data.filename;
        refAudio.src = URL.createObjectURL(file);
        refName.textContent = file.name;
        refPlayer.classList.remove("hidden");
        saveVoiceRow.classList.remove("hidden");
        uploadLabel.textContent = "Drop audio here";
        updateGenerateBtn();
    } catch (err) {
        showError(err.message);
        uploadLabel.textContent = "Drop audio here";
    }
}

textInput.addEventListener("input", () => {
    const len = textInput.value.length;
    charCount.textContent = len;
    charWarning.classList.toggle("hidden", len <= 5000);
    updateGenerateBtn();
});

document.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
        document.querySelectorAll(".preset-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        exaggeration.value = btn.dataset.exag;
        cfgWeight.value = btn.dataset.cfg;
        temperature.value = btn.dataset.temp;
        exagVal.textContent = btn.dataset.exag;
        cfgVal.textContent = btn.dataset.cfg;
        tempVal.textContent = btn.dataset.temp;
        saveSettings();
    });
});

[exaggeration, cfgWeight, temperature].forEach(el => {
    el.addEventListener("input", () => {
        exagVal.textContent = exaggeration.value;
        cfgVal.textContent = cfgWeight.value;
        tempVal.textContent = temperature.value;
        document.querySelectorAll(".preset-btn").forEach((b) => b.classList.remove("active"));
        saveSettings();
    });
});

langSelect.addEventListener("change", saveSettings);

deleteBtn.addEventListener("click", async () => {
    const filename = deleteBtn.dataset.filename;
    if (!filename) return;
    await deleteOutput(filename);
    resultArea.classList.add("hidden");
    const h = loadHistory().filter(x => x.filename !== filename);
    localStorage.setItem("vc_history", JSON.stringify(h));
    renderHistory();
});

generateBtn.addEventListener("click", async () => {
    hideError();
    resultArea.classList.add("hidden");
    if (!state.refFilename || !textInput.value.trim()) return;

    state.generating = true;
    generateBtn.disabled = true;
    btnText.textContent = "Generating...";
    btnSpinner.classList.remove("hidden");
    progressContainer.classList.remove("hidden");
    progressFill.style.width = "0%";
    progressText.textContent = "Estimating...";

    const text = textInput.value;
    const est = Math.ceil(text.length / 300) || 1;
    const t0 = performance.now();
    let fake = 0;
    const iv = setInterval(() => {
        if (fake < 85) { fake += Math.random() * 3; progressFill.style.width = fake + "%"; progressText.textContent = `~${Math.min(est, Math.round(fake / (85 / est)))}/${est} chunks`; }
    }, 1000);

    try {
        const formData = new FormData();
        formData.append("text", text);
        formData.append("reference", state.refFilename);
        formData.append("language_id", langSelect.value);
        formData.append("exaggeration", exaggeration.value);
        formData.append("cfg_weight", cfgWeight.value);
        formData.append("temperature", temperature.value);
        formData.append("auto_emotion", "true");
        const fxConfig = getEffectsConfig();
        formData.append("effects_preset", fxConfig.preset);
        if (fxConfig.custom) formData.append("effects", fxConfig.custom);

        const resp = await fetch("/api/generate", { method: "POST", body: formData });
        const data = await resp.json();
        clearInterval(iv);
        if (!resp.ok) throw new Error(data.detail || "Generation failed");

        progressFill.style.width = "100%";
        progressText.textContent = "Done!";
        const elapsed = ((performance.now() - t0) / 1000).toFixed(1);
        resultAudio.src = data.url;
        downloadBtn.href = data.url;
        downloadBtn.download = data.filename;
        deleteBtn.dataset.filename = data.filename;
        genTime.textContent = `Generated in ${elapsed}s`;
        resultArea.classList.remove("hidden");
        saveToHistory(data.filename, data.url, text);
    } catch (err) {
        clearInterval(iv);
        showError(err.message);
    } finally {
        state.generating = false;
        generateBtn.disabled = false;
        btnText.textContent = "Generate Voice";
        btnSpinner.classList.add("hidden");
        setTimeout(() => progressContainer.classList.add("hidden"), 1500);
        updateGenerateBtn();
    }
});

document.querySelectorAll(".fx-preset-btn").forEach(btn => {
    btn.addEventListener("click", () => {
        document.querySelectorAll(".fx-preset-btn").forEach(b => b.classList.remove("active"));
        btn.classList.add("active");
        activeEffectsPreset = btn.dataset.preset;
        if (activeEffectsPreset === "custom") {
            customEffectsPanel.classList.remove("hidden");
        } else {
            customEffectsPanel.classList.add("hidden");
        }
    });
});

document.querySelectorAll("#customEffectsPanel input[type='checkbox']").forEach(cb => {
    cb.addEventListener("change", () => {
        const fxGroup = document.querySelector(`.fx-group[data-fx-group="${cb.dataset.fx}"]`);
        if (fxGroup) fxGroup.style.display = cb.checked ? "" : "none";
    });
});

document.querySelectorAll("#customEffectsPanel input[type='range']").forEach(slider => {
    slider.addEventListener("input", () => {
        slider.nextElementSibling.textContent = slider.value;
    });
});

function getEffectsConfig() {
    if (activeEffectsPreset === "none") return { preset: "none", custom: "" };
    if (activeEffectsPreset !== "custom") return { preset: activeEffectsPreset, custom: "" };

    const effects = [];
    const toggles = document.querySelectorAll("#customEffectsPanel input[type='checkbox']");
    toggles.forEach(cb => {
        if (!cb.checked) return;
        const fxType = cb.dataset.fx;
        const params = {};
        document.querySelectorAll(`#customEffectsPanel input[data-param^="${fxType}."]`).forEach(slider => {
            const paramName = slider.dataset.param.split(".")[1];
            params[paramName] = parseFloat(slider.value);
        });
        effects.push({ type: fxType, enabled: true, params });
    });
    return { preset: "custom", custom: JSON.stringify(effects) };
}

loadSettings();
renderHistory();
loadVoices();
