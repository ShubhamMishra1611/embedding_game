// === Embedding Game Client ===

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => document.querySelectorAll(sel);

// Screens
const startScreen = $("#start-screen");
const gameScreen = $("#game-screen");
const winScreen = $("#win-screen");
const loseScreen = $("#lose-screen");

// State
let ws = null;
let gameState = {
    difficulty: "easy",
    targetWord: "",
    nDims: 5,
    isRobot: false,
    sliderMins: [],
    sliderMaxs: [],
    timeLimit: 120,
    timeLeft: 120,
    timerInterval: null,
    moveCount: 0,
    bestSimilarity: -1,
    bestWord: "",
};

// --- Screen Management ---
function showScreen(screen) {
    $$(".screen").forEach((s) => s.classList.remove("active"));
    screen.classList.add("active");
}

// --- WebSocket ---
function connectWS() {
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    ws = new WebSocket(`${proto}//${location.host}/ws`);

    ws.onopen = () => console.log("Connected");
    ws.onclose = () => {
        console.log("Disconnected, reconnecting...");
        setTimeout(connectWS, 1000);
    };
    ws.onmessage = (e) => handleMessage(JSON.parse(e.data));
}

function handleMessage(data) {
    if (data.type === "game_start") {
        setupGame(data);
    } else if (data.type === "update") {
        updateDisplay(data);
    }
}

// --- Game Setup ---
function setupGame(data) {
    gameState.targetWord = data.target_word;
    gameState.nDims = data.n_dims;
    gameState.isRobot = data.is_robot;
    gameState.sliderMins = data.slider_mins;
    gameState.sliderMaxs = data.slider_maxs;
    gameState.timeLimit = data.time_limit;
    gameState.timeLeft = data.time_limit;
    gameState.moveCount = 0;
    gameState.bestSimilarity = -1;
    gameState.bestWord = "";

    // UI
    $("#target-word").textContent = data.target_word;
    $("#diff-badge").textContent = gameState.difficulty.toUpperCase();
    updateTimer();

    // Build sliders
    buildSliders(data.n_dims, data.slider_mins, data.slider_maxs);

    // Start timer
    if (gameState.timerInterval) clearInterval(gameState.timerInterval);
    gameState.timerInterval = setInterval(tick, 1000);

    showScreen(gameScreen);

    // Initial update
    sendSliderValues();
}

function buildSliders(n, mins, maxs) {
    const container = $("#sliders-container");
    container.innerHTML = "";

    for (let i = 0; i < n; i++) {
        const row = document.createElement("div");
        row.className = "slider-row";

        const label = document.createElement("span");
        label.className = "slider-label";
        label.textContent = `d${i}`;

        const input = document.createElement("input");
        input.type = "range";
        input.min = mins[i];
        input.max = maxs[i];
        input.step = ((maxs[i] - mins[i]) / 1000).toFixed(6);
        input.value = 0;
        input.dataset.idx = i;

        const value = document.createElement("span");
        value.className = "slider-value";
        value.textContent = "0.00";
        value.id = `sv-${i}`;

        input.addEventListener("input", (e) => {
            value.textContent = parseFloat(e.target.value).toFixed(2);
            debouncedSend();
            gameState.moveCount++;
        });

        row.appendChild(label);
        row.appendChild(input);
        row.appendChild(value);
        container.appendChild(row);
    }
}

// --- Debounced slider send ---
let sendTimeout = null;
function debouncedSend() {
    if (sendTimeout) clearTimeout(sendTimeout);
    sendTimeout = setTimeout(sendSliderValues, 50);
}

function sendSliderValues() {
    const sliders = $$("#sliders-container input[type=range]");
    const values = Array.from(sliders).map((s) => parseFloat(s.value));

    if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(
            JSON.stringify({
                action: "update_sliders",
                values: values,
                n_dims: gameState.nDims,
                is_robot: gameState.isRobot,
                target_word: gameState.targetWord,
            })
        );
    }
}

// --- Update Display ---
function updateDisplay(data) {
    // Nearest words
    const list = $("#nearest-list");
    list.innerHTML = "";
    data.nearest.forEach((item, i) => {
        const div = document.createElement("div");
        div.className = "nearest-item";
        if (i === 0) div.classList.add("top");
        if (item.word === gameState.targetWord) div.classList.add("is-target");

        div.innerHTML = `
            <span class="rank">${i + 1}</span>
            <span class="word">${item.word}</span>
            <span class="sim">${(item.sim * 100).toFixed(1)}%</span>
        `;
        list.appendChild(div);
    });

    // Current closest
    if (data.nearest.length > 0) {
        $("#current-word").textContent = data.nearest[0].word;
    }

    // Similarity bar
    const simPct = Math.max(0, Math.min(100, ((data.target_similarity + 1) / 2) * 100));
    $("#sim-bar").style.width = `${simPct}%`;
    $("#sim-label").textContent = `${(data.target_similarity * 100).toFixed(1)}%`;

    // Temperature
    const temp = data.target_similarity;
    let tempText, tempEmoji;
    if (temp > 0.9) { tempEmoji = "🔥"; tempText = "On Fire!"; }
    else if (temp > 0.7) { tempEmoji = "🟠"; tempText = "Hot"; }
    else if (temp > 0.5) { tempEmoji = "🟡"; tempText = "Warm"; }
    else if (temp > 0.3) { tempEmoji = "🔵"; tempText = "Cool"; }
    else { tempEmoji = "❄️"; tempText = "Cold"; }
    $("#temperature").textContent = `${tempEmoji} ${tempText}`;

    // Track best
    if (data.target_similarity > gameState.bestSimilarity) {
        gameState.bestSimilarity = data.target_similarity;
        if (data.nearest.length > 0) {
            gameState.bestWord = data.nearest[0].word;
        }
    }

    // Win check
    if (data.won) {
        clearInterval(gameState.timerInterval);
        const elapsed = gameState.timeLimit - gameState.timeLeft;
        const mins = Math.floor(elapsed / 60);
        const secs = elapsed % 60;

        $("#win-word").textContent = gameState.targetWord;
        $("#win-time").textContent = `Time: ${mins}:${secs.toString().padStart(2, "0")}`;
        $("#win-moves").textContent = `Moves: ${gameState.moveCount}`;
        showScreen(winScreen);
    }
}

// --- Timer ---
function tick() {
    gameState.timeLeft--;
    updateTimer();

    if (gameState.timeLeft <= 0) {
        clearInterval(gameState.timerInterval);
        // Lose
        $("#lose-word").textContent = `Target was: ${gameState.targetWord}`;
        $("#lose-closest").textContent = `Best match: ${gameState.bestWord} (${(gameState.bestSimilarity * 100).toFixed(1)}%)`;
        showScreen(loseScreen);
    }
}

function updateTimer() {
    const mins = Math.floor(gameState.timeLeft / 60);
    const secs = gameState.timeLeft % 60;
    const timerEl = $("#timer");
    timerEl.textContent = `${mins}:${secs.toString().padStart(2, "0")}`;

    if (gameState.timeLeft <= 30) {
        timerEl.classList.add("urgent");
    } else {
        timerEl.classList.remove("urgent");
    }
}

// --- Event Listeners ---

// Difficulty buttons
$$(".diff-btn[data-diff]").forEach((btn) => {
    btn.addEventListener("click", () => {
        gameState.difficulty = btn.dataset.diff;
        ws.send(
            JSON.stringify({
                action: "new_game",
                difficulty: btn.dataset.diff,
            })
        );
    });
});

// Back button
$("#back-btn").addEventListener("click", () => {
    clearInterval(gameState.timerInterval);
    showScreen(startScreen);
});

// Randomize
$("#randomize-btn").addEventListener("click", () => {
    const sliders = $$("#sliders-container input[type=range]");
    sliders.forEach((s, i) => {
        const min = gameState.sliderMins[i];
        const max = gameState.sliderMaxs[i];
        s.value = min + Math.random() * (max - min);
        $(`#sv-${i}`).textContent = parseFloat(s.value).toFixed(2);
    });
    sendSliderValues();
    gameState.moveCount++;
});

// Reset
$("#reset-btn").addEventListener("click", () => {
    const sliders = $$("#sliders-container input[type=range]");
    sliders.forEach((s, i) => {
        s.value = 0;
        $(`#sv-${i}`).textContent = "0.00";
    });
    sendSliderValues();
});

// Play again / retry
$("#play-again-btn").addEventListener("click", () => showScreen(startScreen));
$("#retry-btn").addEventListener("click", () => showScreen(startScreen));

// --- Init ---
connectWS();
