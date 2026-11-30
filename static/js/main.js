
function toggleSiteNavigation() {
  const nav = document.getElementById("site-navigation");
  const toggle = document.querySelector(".nav-toggle");

  if (!nav || !toggle) return;

  const open = nav.classList.toggle("is-open");
  toggle.setAttribute("aria-expanded", String(open));
}

async function loadQuote() {
  const quoteBox = document.getElementById("quoteBox");
  if (!quoteBox) return;

  try {
    const response = await fetch("/api/quote");
    if (!response.ok) throw new Error("Quote request failed");

    const data = await response.json();
    quoteBox.textContent = data.quote;
  } catch (error) {
    quoteBox.textContent =
      "Take a slow breath. You are allowed to pause.";
  }
}

async function renderTrendChart() {
  const canvas = document.getElementById("trendChart");
  if (!canvas) return;

  const chartPanel =
    canvas.closest(".chart-panel") || canvas.parentElement;

  const showEmptyState = (title, message) => {
    canvas.style.display = "none";

    let empty = chartPanel.querySelector(".trend-empty-state");

    if (!empty) {
      empty = document.createElement("div");
      empty.className = "trend-empty-state";

      empty.innerHTML = `
        <div class="trend-empty-art" aria-hidden="true">
          <div class="trend-art-sun"></div>
          <div class="trend-art-line trend-art-line-one"></div>
          <div class="trend-art-line trend-art-line-two"></div>
          <div class="trend-art-line trend-art-line-three"></div>
          <div class="trend-art-leaf">✦</div>
          <div class="trend-art-caption">
            <i class="fa-solid fa-heart-pulse"></i>
            Your wellbeing journey
          </div>
        </div>
        <div class="trend-empty-copy">
          <span class="trend-empty-kicker">
            <i class="fa-solid fa-seedling"></i>
            A little progress, day by day
          </span>
          <h3 class="trend-empty-title"></h3>
          <p class="trend-empty-message"></p>
          <a class="btn primary trend-empty-action" href="/assessment">
            <i class="fa-solid fa-plus" aria-hidden="true"></i>
            Start a check-in
          </a>
        </div>
      `;

      chartPanel.appendChild(empty);
    }

    empty.querySelector(".trend-empty-title").textContent = title;
    empty.querySelector(".trend-empty-message").textContent = message;

    const action = empty.querySelector(".trend-empty-action");

    action.style.display = title.toLowerCase().includes("couldn't")
      ? "none"
      : "inline-flex";
  };

  try {
    if (typeof Chart === "undefined") {
      showEmptyState(
        "Your trends are getting ready",
        "The chart library could not load. Refresh the page when you're online, or keep using your daily check-ins."
      );
      return;
    }

    const response = await fetch("/api/chart-data");

    if (!response.ok) {
      showEmptyState(
        "Your trends are getting ready",
        "We couldn't load your trend data just now. Your check-ins are still separate from this visual and you can try again in a moment."
      );
      return;
    }

    const data = await response.json();

    if (!Array.isArray(data.labels) || data.labels.length === 0) {
      showEmptyState(
        "Your story starts with one check-in",
        "Complete a wellbeing check-in and your mood, stress, and energy patterns will appear here over time."
      );
      return;
    }

    const empty = chartPanel.querySelector(".trend-empty-state");
    if (empty) empty.remove();

    canvas.style.display = "block";

    const oldNote = chartPanel.querySelector(".chart-note");
    if (oldNote) oldNote.remove();

    if (data.labels.length === 1) {
      const note = document.createElement("p");
      note.className = "chart-note";
      note.innerHTML =
        '<i class="fa-regular fa-lightbulb" aria-hidden="true"></i> Your first check-in is in. Add a few more over time to reveal your personal pattern.';
      chartPanel.appendChild(note);
    }

    if (canvas._trendChart) {
      canvas._trendChart.destroy();
    }

    canvas._trendChart = new Chart(canvas, {
      type: "line",
      data: {
        labels: data.labels,
        datasets: [
          {
            label: "Mood",
            data: data.mood,
            tension: 0.38,
            borderWidth: 3,
            pointRadius: 4,
            pointHoverRadius: 6,
            borderColor: "#d96b60",
            pointBackgroundColor: "#d96b60",
            fill: false
          },
          {
            label: "Stress",
            data: data.stress,
            tension: 0.38,
            borderWidth: 3,
            pointRadius: 4,
            pointHoverRadius: 6,
            borderColor: "#8b6bb8",
            pointBackgroundColor: "#8b6bb8",
            fill: false
          },
          {
            label: "Energy",
            data: data.energy,
            tension: 0.38,
            borderWidth: 3,
            pointRadius: 4,
            pointHoverRadius: 6,
            borderColor: "#399b83",
            pointBackgroundColor: "#399b83",
            fill: false
          }
        ]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: {
            position: "bottom",
            labels: {
              color: "#514344",
              usePointStyle: true,
              boxWidth: 8,
              padding: 18
            }
          }
        },
        scales: {
          x: {
            ticks: { color: "#76686a" },
            grid: {
              color: "rgba(90,65,65,.07)",
              drawBorder: false
            }
          },
          y: {
            beginAtZero: true,
            suggestedMax: 10,
            ticks: {
              color: "#76686a",
              stepSize: 2
            },
            grid: {
              color: "rgba(90,65,65,.09)",
              drawBorder: false
            }
          }
        }
      }
    });
  } catch (error) {
    console.error("Trend chart error:", error);

    showEmptyState(
      "Your trends are getting ready",
      "We couldn't display the chart right now. Please refresh the page and try again."
    );
  }
}

function renderAdminTrendChart() {
  const canvas = document.getElementById("adminTrendChart");
  const holder = document.getElementById("adminChartData");

  if (!canvas || !holder) return;

  const panel = canvas.closest(".chart-panel") || canvas.parentElement;

  let labels;
  let values;

  try {
    labels = JSON.parse(holder.dataset.labels || "[]");
    values = JSON.parse(holder.dataset.values || "[]");
  } catch (error) {
    console.error("Admin chart data error:", error);
    return;
  }

  const existing = panel.querySelector(
    ".admin-chart-message, .admin-chart-fallback"
  );

  if (existing) existing.remove();

  if (
    !labels.length ||
    !values.length ||
    !values.some((value) => Number(value) > 0)
  ) {
    canvas.style.display = "none";

    const message = document.createElement("div");
    message.className = "admin-chart-message";

    message.innerHTML = `
      <i class="fa-solid fa-chart-column" aria-hidden="true"></i>
      <h3>No check-ins to chart yet</h3>
      <p>
        When assessments are submitted, the daily check-in
        volume will appear here.
      </p>
    `;

    panel.appendChild(message);
    return;
  }

  canvas.style.display = "block";

  const cleanValues = values.map((value) => Number(value) || 0);

  if (typeof Chart !== "undefined") {
    if (canvas._adminChart) {
      canvas._adminChart.destroy();
    }

    canvas._adminChart = new Chart(canvas, {
      type: "bar",
      data: {
        labels,
        datasets: [
          {
            label: "Assessments submitted",
            data: cleanValues,
            backgroundColor: "rgba(224, 105, 91, 0.82)",
            hoverBackgroundColor: "#c94f45",
            borderColor: "#c94f45",
            borderWidth: 1.5,
            borderRadius: 8,
            maxBarThickness: 44
          }
        ]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: {
            callbacks: {
              label: (context) =>
                ` ${context.parsed.y} assessment${
                  context.parsed.y === 1 ? "" : "s"
                }`
            }
          }
        },
        scales: {
          x: {
            ticks: {
              color: "#514653",
              maxRotation: 0,
              autoSkip: true
            },
            grid: { display: false },
            border: { color: "#e8d9d3" }
          },
          y: {
            beginAtZero: true,
            ticks: {
              color: "#514653",
              precision: 0,
              stepSize: 1
            },
            grid: { color: "#eee4df" },
            border: { display: false }
          }
        }
      }
    });

    return;
  }

  // SVG fallback if Chart.js is unavailable.
  canvas.style.display = "none";

  const fallback = document.createElement("div");
  fallback.className = "admin-chart-fallback";

  const width = 640;
  const height = 300;
  const left = 42;
  const right = 16;
  const top = 18;
  const bottom = 48;

  const plotW = width - left - right;
  const plotH = height - top - bottom;
  const maxValue = Math.max(1, ...cleanValues);
  const slot = plotW / labels.length;
  const barW = Math.min(42, slot * 0.58);

  let svg = `
    <svg viewBox="0 0 ${width} ${height}"
         role="img"
         aria-label="Daily assessment check-in volume bar chart">
  `;

  for (let tick = 0; tick <= maxValue; tick++) {
    const y = top + plotH - (tick / maxValue) * plotH;

    svg += `
      <line x1="${left}" y1="${y}"
            x2="${width - right}" y2="${y}"
            stroke="#eee4df" stroke-width="1"/>
      <text x="${left - 10}" y="${y + 4}"
            text-anchor="end" fill="#514653"
            font-size="11">${tick}</text>
    `;
  }

  cleanValues.forEach((value, index) => {
    const x = left + index * slot + (slot - barW) / 2;
    const barH = (value / maxValue) * plotH;
    const y = top + plotH - barH;

    svg += `
      <rect x="${x}" y="${y}"
            width="${barW}" height="${Math.max(0, barH)}"
            rx="5" fill="#df695b"/>
      <text x="${x + barW / 2}"
            y="${Math.max(top + 12, y - 6)}"
            text-anchor="middle" fill="#49383a"
            font-size="11" font-weight="700">${value}</text>
    `;

    if (
      labels.length <= 10 ||
      index % Math.ceil(labels.length / 8) === 0
    ) {
      const label = String(labels[index]).slice(5);

      svg += `
        <text x="${x + barW / 2}" y="${height - 20}"
              text-anchor="middle" fill="#514653"
              font-size="10">${label}</text>
      `;
    }
  });

  svg += "</svg>";
  fallback.innerHTML = svg;
  panel.appendChild(fallback);
}

// ====================================================
// WEATHER WELLNESS WIDGET
// ====================================================

async function loadWeather() {
  const cityInput = document.getElementById("cityInput");
  const status = document.getElementById("weatherStatus");
  const weatherData = document.getElementById("weatherData");

  if (!cityInput || !status || !weatherData) {
    return;
  }

  const city = cityInput.value.trim() || "Greater Noida";

  status.textContent = "Checking live weather...";
  weatherData.style.display = "none";

  try {
    // Step 1: Convert city name into coordinates.
    const geoUrl = new URL(
      "https://geocoding-api.open-meteo.com/v1/search"
    );

    geoUrl.searchParams.set("name", city);
    geoUrl.searchParams.set("count", "1");
    geoUrl.searchParams.set("language", "en");
    geoUrl.searchParams.set("format", "json");

    const geoResponse = await fetch(geoUrl.toString());

    if (!geoResponse.ok) {
      throw new Error("Unable to search for the city.");
    }

    const geoData = await geoResponse.json();

    if (!geoData.results || geoData.results.length === 0) {
      throw new Error(
        "City not found. Please enter a valid city name."
      );
    }

    const location = geoData.results[0];

    // Step 2: Request current weather.
    const weatherUrl = new URL(
      "https://api.open-meteo.com/v1/forecast"
    );

    weatherUrl.searchParams.set(
      "latitude",
      String(location.latitude)
    );

    weatherUrl.searchParams.set(
      "longitude",
      String(location.longitude)
    );

    weatherUrl.searchParams.set(
      "current",
      "temperature_2m,relative_humidity_2m,wind_speed_10m,weather_code"
    );

    weatherUrl.searchParams.set("timezone", "auto");

    const weatherResponse = await fetch(weatherUrl.toString());

    if (!weatherResponse.ok) {
      throw new Error("Weather service is currently unavailable.");
    }

    const weather = await weatherResponse.json();

    if (!weather.current) {
      throw new Error("Current weather data is unavailable.");
    }

    const current = weather.current;

    const cityElement = document.getElementById("weatherCity");
    const tempElement = document.getElementById("weatherTemp");
    const windElement = document.getElementById("weatherWind");

    if (!cityElement || !tempElement || !windElement) {
      throw new Error("Weather display elements are missing.");
    }

    cityElement.textContent =
      `${location.name}, ${location.country}`;

    tempElement.textContent =
      `${current.temperature_2m} °C`;

    windElement.textContent =
      `${current.wind_speed_10m} km/h`;

    status.textContent = "Live weather updated successfully!";
    weatherData.style.display = "block";

  } catch (error) {
    console.error("Weather widget error:", error);

    status.textContent =
      error.message || "Unable to load weather. Please try again.";

    weatherData.style.display = "none";
  }
}

// Required for onclick="loadWeather()" in dashboard.html.
window.loadWeather = loadWeather;

// ====================================================
// INITIALIZE PAGE FEATURES
// ====================================================

document.addEventListener("DOMContentLoaded", () => {
  loadQuote();
  renderTrendChart();
  loadWeather();
  renderAdminTrendChart();

  const cityInput = document.getElementById("cityInput");

  if (cityInput) {
    cityInput.addEventListener("keydown", (event) => {
      if (event.key === "Enter") {
        event.preventDefault();
        loadWeather();
      }
    });
  }
});
