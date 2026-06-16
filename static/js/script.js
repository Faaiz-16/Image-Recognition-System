/**
 * Image Recognition System - Frontend Script (Module 7)
 * Handles image preview, API calls to Flask /predict, and result display.
 */

// ---------------------------------------------------------------------------
// DOM Elements
// ---------------------------------------------------------------------------
const imageInput = document.getElementById("imageInput");
const uploadBtn = document.getElementById("uploadBtn");
const predictBtn = document.getElementById("predictBtn");
const imagePreview = document.getElementById("imagePreview");
const previewPlaceholder = document.getElementById("previewPlaceholder");
const loadingIndicator = document.getElementById("loadingIndicator");
const errorMessage = document.getElementById("errorMessage");
const resultCard = document.getElementById("resultCard");
const predictedClassEl = document.getElementById("predictedClass");
const confidenceValueEl = document.getElementById("confidenceValue");
const confidenceBarEl = document.getElementById("confidenceBar");
const topPredictionsList = document.getElementById("topPredictionsList");
const themeToggle = document.getElementById("themeToggle");
const themeToggleIcon = document.getElementById("themeToggleIcon");
const themeToggleLabel = document.getElementById("themeToggleLabel");

// Store selected file for prediction
let selectedFile = null;

// Allowed file types (must match backend)
const ALLOWED_TYPES = ["image/jpeg", "image/png", "image/jpg", "image/bmp", "image/webp"];
const MAX_FILE_SIZE_MB = 16;

// Theme settings
const THEME_STORAGE_KEY = "irs-theme";

// ---------------------------------------------------------------------------
// Theme (Dark / Light mode)
// ---------------------------------------------------------------------------

/**
 * Apply the selected theme to the page and update toggle button labels.
 * @param {string} theme - "light" or "dark"
 */
function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem(THEME_STORAGE_KEY, theme);

    if (theme === "dark") {
        themeToggleIcon.textContent = "☀️";
        themeToggleLabel.textContent = "Light";
        themeToggle.setAttribute("aria-label", "Switch to light mode");
    } else {
        themeToggleIcon.textContent = "🌙";
        themeToggleLabel.textContent = "Dark";
        themeToggle.setAttribute("aria-label", "Switch to dark mode");
    }
}

/**
 * Initialize theme from localStorage or system preference.
 */
function initTheme() {
    const savedTheme = localStorage.getItem(THEME_STORAGE_KEY);
    const prefersDark = window.matchMedia("(prefers-color-scheme: dark)").matches;
    const theme = savedTheme || (prefersDark ? "dark" : "light");
    applyTheme(theme);
}

/**
 * Toggle between dark and light mode.
 */
function toggleTheme() {
    const currentTheme = document.documentElement.getAttribute("data-theme") || "light";
    applyTheme(currentTheme === "dark" ? "light" : "dark");
}

// ---------------------------------------------------------------------------
// Event Listeners
// ---------------------------------------------------------------------------

// Initialize theme on page load
initTheme();

// Theme toggle button
themeToggle.addEventListener("click", toggleTheme);

// Open file picker when "Choose Image" is clicked
uploadBtn.addEventListener("click", function () {
    imageInput.click();
});

// Handle file selection from input
imageInput.addEventListener("change", function (event) {
    const file = event.target.files[0];

    if (!file) {
        return;
    }

    handleFileSelection(file);
});

// Run prediction when "Predict Object" is clicked
predictBtn.addEventListener("click", function () {
    if (!selectedFile) {
        showError("Please select an image first.");
        return;
    }

    runPrediction(selectedFile);
});

// ---------------------------------------------------------------------------
// Functions
// ---------------------------------------------------------------------------

/**
 * Validate and preview the selected image file.
 * @param {File} file - User selected image file
 */
function handleFileSelection(file) {
    hideError();
    resultCard.classList.add("hidden");

    // Validate file type
    if (!ALLOWED_TYPES.includes(file.type)) {
        showError("Invalid file type. Please use JPG, PNG, BMP, or WEBP.");
        resetFileSelection();
        return;
    }

    // Validate file size
    const maxBytes = MAX_FILE_SIZE_MB * 1024 * 1024;
    if (file.size > maxBytes) {
        showError(`File is too large. Maximum size is ${MAX_FILE_SIZE_MB} MB.`);
        resetFileSelection();
        return;
    }

    selectedFile = file;

    // Show image preview using FileReader
    const reader = new FileReader();

    reader.onload = function (e) {
        imagePreview.src = e.target.result;
        imagePreview.classList.remove("hidden");
        previewPlaceholder.classList.add("hidden");
    };

    reader.readAsDataURL(file);

    // Enable predict button
    predictBtn.disabled = false;
    uploadBtn.textContent = "Change Image";
}

/**
 * Reset file input and preview state.
 */
function resetFileSelection() {
    selectedFile = null;
    imageInput.value = "";
    imagePreview.src = "";
    imagePreview.classList.add("hidden");
    previewPlaceholder.classList.remove("hidden");
    predictBtn.disabled = true;
    uploadBtn.textContent = "Choose Image";
}

/**
 * Send image to Flask /predict endpoint and display results.
 * @param {File} file - Image file to predict
 */
async function runPrediction(file) {
    hideError();
    setLoading(true);
    resultCard.classList.add("hidden");

    // Build form data with image file
    const formData = new FormData();
    formData.append("image", file);

    try {
        const response = await fetch("/predict", {
            method: "POST",
            body: formData,
        });

        const data = await response.json();

        if (!response.ok || data.status !== "success") {
            throw new Error(data.message || "Prediction failed. Please try again.");
        }

        displayResults(data);
    } catch (error) {
        showError(error.message || "Network error. Is the Flask server running?");
    } finally {
        setLoading(false);
    }
}

/**
 * Update UI with prediction results from API response.
 * @param {Object} data - JSON response from /predict
 */
function displayResults(data) {
    const predictedClass = data.predicted_class || "Unknown";
    const confidence = parseFloat(data.confidence) || 0;

    // Update predicted class and confidence
    predictedClassEl.textContent = predictedClass;
    confidenceValueEl.textContent = `${confidence.toFixed(2)}%`;
    confidenceBarEl.style.width = `${Math.min(confidence, 100)}%`;

    // Build top 3 predictions list
    topPredictionsList.innerHTML = "";

    const topPredictions = data.top_predictions || [];

    topPredictions.forEach(function (item, index) {
        const listItem = document.createElement("li");
        listItem.innerHTML = `
            <span class="prediction-class">${index + 1}. ${item.class}</span>
            <span class="prediction-confidence">${item.confidence.toFixed(2)}%</span>
        `;
        topPredictionsList.appendChild(listItem);
    });

    resultCard.classList.remove("hidden");
}

/**
 * Show error message to the user.
 * @param {string} message - Error text
 */
function showError(message) {
    errorMessage.textContent = message;
    errorMessage.classList.remove("hidden");
}

/**
 * Hide error message.
 */
function hideError() {
    errorMessage.textContent = "";
    errorMessage.classList.add("hidden");
}

/**
 * Toggle loading state on buttons and spinner.
 * @param {boolean} isLoading - Whether prediction is in progress
 */
function setLoading(isLoading) {
    if (isLoading) {
        loadingIndicator.classList.remove("hidden");
        predictBtn.disabled = true;
        uploadBtn.disabled = true;
    } else {
        loadingIndicator.classList.add("hidden");
        predictBtn.disabled = !selectedFile;
        uploadBtn.disabled = false;
    }
}
