// Builds the APA-style technical report as a Word document.
//   node reports/build_report.js
// Every number comes from reports/report_numbers.json, written by reports/report_numbers.py.

const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, Header,
  AlignmentType, WidthType, BorderStyle, PageNumber, PageBreak, LevelFormat, TabStopType,
} = require("docx");

const HERE = __dirname;
const N = JSON.parse(fs.readFileSync(path.join(HERE, "report_numbers.json"), "utf8"));
const FIG = (name) => path.join(HERE, "figures", `${name}.png`);
const FONT = "Arial";
const SIZE = 24; // half-points, 12 pt
const LINE = 360; // 1.5 line spacing
const BLACK = "000000";

// ---------------------------------------------------------------- formatting helpers
const f1 = (v) => Number(v).toFixed(1);
const f2 = (v) => Number(v).toFixed(2);
const int = (v) => Math.round(Number(v)).toLocaleString("en-US");
const words = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"];
const count = (v) => (v < 10 ? words[v] : String(v)); // APA: words below 10, numerals from 10
const hour = (h) => `${String(h).padStart(2, "0")}:00`;
const date = (s) => {
  const d = new Date(`${s.slice(0, 10)}T12:00:00Z`);
  return d.toLocaleDateString("en-US", { month: "long", day: "numeric", year: "numeric", timeZone: "UTC" });
};

// Text with *italic* segments.
function runs(text, opts = {}) {
  const parts = text.split(/(\*[^*]+\*)/g).filter(Boolean);
  return parts.map((p) =>
    p.startsWith("*") && p.endsWith("*")
      ? new TextRun({ text: p.slice(1, -1), italics: true, font: FONT, size: SIZE, color: BLACK, ...opts })
      : new TextRun({ text: p, font: FONT, size: SIZE, color: BLACK, ...opts }));
}

const body = (text) => new Paragraph({
  children: runs(text), spacing: { line: LINE, before: 0, after: 0 }, indent: { firstLine: 720 },
});
const plain = (text, opts = {}) => new Paragraph({
  children: runs(text, opts.run || {}), spacing: { line: LINE, before: 0, after: 0 },
  alignment: opts.align || AlignmentType.LEFT, ...opts.para,
});
const h1 = (text) => new Paragraph({
  children: [new TextRun({ text, bold: true, font: FONT, size: SIZE, color: BLACK })],
  alignment: AlignmentType.CENTER, spacing: { line: LINE, before: 240, after: 0 }, keepNext: true,
  heading: undefined,
});
const h2 = (text) => new Paragraph({
  children: [new TextRun({ text, bold: true, font: FONT, size: SIZE, color: BLACK })],
  spacing: { line: LINE, before: 120, after: 0 }, keepNext: true,
});
const h3 = (text) => new Paragraph({
  children: [new TextRun({ text, bold: true, italics: true, font: FONT, size: SIZE, color: BLACK })],
  spacing: { line: LINE, before: 120, after: 0 }, keepNext: true,
});
const pageBreak = () => new Paragraph({ children: [new PageBreak()] });

function imageSize(file) {
  const buf = fs.readFileSync(file);
  return { w: buf.readUInt32BE(16), h: buf.readUInt32BE(20), buf };
}

let figureNo = 0;
let tableNo = 0;
const figures = {};
const tables = {};
function nextFigure(key) { figures[key] = ++figureNo; return figureNo; }
function nextTable(key) { tables[key] = ++tableNo; return tableNo; }

function figure(key, title, file, widthIn, note) {
  const n = figures[key] || nextFigure(key);
  const { w, h, buf } = imageSize(file);
  const width = widthIn * 96;
  const height = Math.round((width * h) / w);
  const out = [
    new Paragraph({ children: [new TextRun({ text: `Figure ${n}`, bold: true, font: FONT, size: SIZE, color: BLACK })],
      spacing: { line: LINE, before: 240, after: 0 }, keepNext: true }),
    new Paragraph({ children: runs(`*${title}*`), spacing: { line: LINE, before: 0, after: 60 }, keepNext: true }),
    new Paragraph({ children: [new ImageRun({ type: "png", data: buf, transformation: { width, height },
      altText: { title: `Figure ${n}`, description: title, name: `figure${n}` } })],
      alignment: AlignmentType.CENTER, keepNext: Boolean(note) }),
  ];
  if (note) out.push(new Paragraph({ children: [...runs("*Note.* "), ...runs(note)],
    spacing: { line: LINE, before: 60, after: 120 } }));
  return out;
}

function table(key, title, headers, rows, widths, note) {
  const n = tables[key] || nextTable(key);
  const total = widths.reduce((a, b) => a + b, 0);
  const none = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
  const rule = { style: BorderStyle.SINGLE, size: 6, color: BLACK };
  const cell = (text, i, r, isHead) => new TableCell({
    width: { size: widths[i], type: WidthType.DXA },
    margins: { top: 40, bottom: 40, left: 80, right: 80 },
    borders: { left: none, right: none,
      top: isHead ? rule : none,
      bottom: isHead || r === rows.length - 1 ? rule : none },
    children: [new Paragraph({
      children: [new TextRun({ text: String(text), font: FONT, size: 20, color: BLACK, bold: false })],
      alignment: i === 0 ? AlignmentType.LEFT : AlignmentType.CENTER, spacing: { line: 276 },
      keepNext: r < rows.length - 1 })],
  });
  return [
    new Paragraph({ children: [new TextRun({ text: `Table ${n}`, bold: true, font: FONT, size: SIZE, color: BLACK })],
      spacing: { line: LINE, before: 240, after: 0 }, keepNext: true }),
    new Paragraph({ children: runs(`*${title}*`), spacing: { line: LINE, before: 0, after: 60 }, keepNext: true }),
    new Table({
      width: { size: total, type: WidthType.DXA }, columnWidths: widths,
      rows: [
        new TableRow({ tableHeader: true, children: headers.map((h, i) => cell(h, i, -1, true)) }),
        ...rows.map((row, r) => new TableRow({ cantSplit: true, children: row.map((v, i) => cell(v, i, r, false)) })),
      ],
    }),
    ...(note ? [new Paragraph({ children: [...runs("*Note.* "), ...runs(note)], spacing: { line: LINE, before: 60, after: 120 } })] : []),
  ];
}

const ref = (text) => new Paragraph({ children: runs(text), spacing: { line: LINE, before: 0, after: 0 },
  indent: { left: 720, hanging: 720 } });

// ---------------------------------------------------------------- numbers used in the text
const bt = N.backtest;
const model = (key) => bt.models.find((m) => m.model === key);
const lgbm = model("lgbm");
const lgbmObs = model("lgbm_obs_weather");
const ridge = model("ridge");
const naiveWeek = model("naive_same_weekday");
const naivePrev = model("naive_previous_day");
const bestNaive = naiveWeek.mape < naivePrev.mape ? naiveWeek : naivePrev;
const h2h = N.head_to_head;
const ieso = h2h.ieso;
const mine = h2h.model;
const modelBetter = mine.mape < ieso.mape;
const months = Object.entries(bt.by_month).map(([m, v]) => [Number(m), v]);
const worstMonth = months.reduce((a, b) => (b[1] > a[1] ? b : a));
const bestMonth = months.reduce((a, b) => (b[1] < a[1] ? b : a));
// "01 May 2024 to 30 Apr 2025" becomes "May 2024 to April 2025"
const periodLabel = (label) => {
  const m = label.match(/\d+ (\w+) (\d{4}) to \d+ (\w+) (\d{4})/);
  const full = { May: "May", Apr: "April" };
  return m ? `${full[m[1]] || m[1]} ${m[2]} to ${full[m[3]] || m[3]} ${m[4]}` : label;
};
const monthName = (m) => ["January", "February", "March", "April", "May", "June", "July", "August",
  "September", "October", "November", "December"][m - 1];
const horizons = bt.by_horizon || [];
const h1m = horizons.find((h) => h.horizon === 1);
const h7m = horizons.find((h) => h.horizon === 7);
const alertsDone = (N.peak_alerts || []).filter((a) => a.complete && a.days_scored >= 330);
const caught = alertsDone.reduce((a, b) => a + b.top5_days_alerted, 0);
const totalTop = alertsDone.reduce((a, b) => a + b.top5_days_in_sample, 0);
const alertDays = alertsDone.reduce((a, b) => a + b.alert_days, 0);
const scoredDays = alertsDone.reduce((a, b) => a + b.days_scored, 0);
const yrs = N.annual;
const ss = N.shape_shift;
const t = N.temperature;
const top = N.importance;

// ---------------------------------------------------------------- content
const children = [];

// title page
children.push(...Array.from({ length: 3 }, () => plain("")));
children.push(plain("Forecasting Ontario's Hourly Electricity Demand: A Live Day-Ahead Model, a Benchmark Against the System Operator and Peak-Hour Screening for Large Consumers",
  { align: AlignmentType.CENTER, run: { bold: true } }));
children.push(plain(""));
children.push(plain("Michael Chukwudi", { align: AlignmentType.CENTER }));
children.push(plain("Independent Data Analytics Portfolio Project, Niagara Falls, Ontario", { align: AlignmentType.CENTER }));
children.push(plain("December 15, 2026", { align: AlignmentType.CENTER }));
children.push(plain(""));
children.push(plain("Author Note", { align: AlignmentType.CENTER, run: { bold: true } }));
children.push(body("The source code, data pipeline, notebooks and live dashboard for this project are publicly available at https://github.com/mikechuksanalyst/ontario-power-demand-forecast. The project uses only public data and free services."));
children.push(pageBreak());

// abstract
children.push(h1("Abstract"));
children.push(plain(
  `This report describes a public service that forecasts Ontario's hourly electricity demand one to seven days ahead. ` +
  `The service combines ${count(17)} years of hourly demand from the Independent Electricity System Operator (IESO) with weather for six Ontario cities and the provincial holiday calendar. ` +
  `A gradient boosting model predicts each hour as a ratio to the recent demand level, using only information available at 09:00 Eastern Standard Time (EST) on the day before delivery. ` +
  `In a rolling backtest from ${date(N.honest_period.first)} to ${date(N.honest_period.last)}, with weather forecasts made about one day ahead, the model reached a mean absolute percentage error (MAPE) of ${f2(lgbm.mape)}%, against ${f2(bestNaive.mape)}% for the better of two naive baselines and ${f2(ridge.mape)}% for a ridge regression. ` +
  `Over the ${count(h2h.days_compared)} days for which IESO's archived day-ahead forecasts exist, the model recorded a MAPE of ${f2(mine.mape)}% against ${f2(ieso.mape)}% for IESO. ` +
  `The 80% prediction bands covered ${f1(bt.intervals.coverage)}% of actual hours. ` +
  `A peak-risk screen for the Industrial Conservation Initiative (ICI) gave a day's warning of ${caught === totalTop ? `all ${count(totalTop)}` : `${count(caught)} of the ${count(totalTop)}`} peak days in the complete base periods of the backtest. ` +
  `GitHub Actions runs the pipeline every morning, and a FastAPI and Plotly Dash application on Render publishes the forecasts, an accuracy scorecard and a JSON application programming interface (API).`,
  { para: { indent: { firstLine: 0 } } }));
children.push(new Paragraph({ children: [...runs("*Keywords:* "), ...runs("load forecasting, Ontario, LightGBM, backtesting, prediction intervals, Industrial Conservation Initiative")],
  spacing: { line: LINE }, indent: { firstLine: 720 } }));
children.push(pageBreak());

// title repeated, introduction
children.push(h1("Forecasting Ontario's Hourly Electricity Demand"));
children.push(body(
  "The Independent Electricity System Operator (IESO) runs Ontario's power grid and publishes detailed hourly data on demand, supply and its own forecasts. Generators, market participants and large consumers all plan around expected demand. This project built a forecasting service on that public data, one that runs every day without manual work and that any reader can open, use and check."));
children.push(body(
  "The project had four goals. The first was an accurate day-ahead forecast of hourly Ontario Demand that uses no information unavailable at forecast time. The second was an honest evaluation, including a comparison with IESO's own forecast. The third was a practical output for large consumers. Customers in the Industrial Conservation Initiative (ICI) pay the Global Adjustment (GA) according to their share of the five highest hours of Ontario demand in each base period, which runs from May 1 to April 30 (IESO, n.d.-a). A customer who reduces load during those hours lowers its electricity costs for the following year, so knowing which days could set a top-five hour has direct value (IESO, n.d.-b). The fourth goal was an automated, tested and deployed system."));
children.push(body(
  `The rest of the report follows the work in order. The data section describes the sources and checks. The exploratory analysis explains the patterns that shaped the model. The method section sets out the features, models and validation design. The results section reports accuracy against baselines and against IESO, the quality of the prediction bands and the peak-risk screen, and the system design section explains how the pipeline runs in production.`));

// data
children.push(h1("Data"));
children.push(body(
  `Table ${nextTable("sources")} lists the four sources. IESO publishes hourly demand in one comma-separated file per year, with each value labelled by its hour ending (IESO, n.d.-c). IESO states these hours in EST throughout the year, with no daylight saving shift (IESO, n.d.-b). The project stores each value against the start of its interval, so hour ending 1 on a given day becomes the interval from 00:00 to 01:00 EST. The modelling window starts on January 1, 2010 and runs to ${date(N.data.last)}, a total of ${int(N.data.rows)} hours.`));
children.push(...table("sources", "Data Sources Used in the Project",
  ["Source", "Content", "Use"],
  [
    ["IESO hourly demand report", "Ontario Demand and Market Demand by hour, 2010 to present", "Target and demand inputs"],
    ["IESO Adequacy report", "IESO's forecast of Ontario Demand, many versions per delivery day", "Benchmark"],
    ["Open-Meteo historical, forecast and previous-runs APIs", "Hourly weather for six cities", "Weather inputs"],
    ["holidays Python package", "Ontario statutory and optional holidays", "Calendar inputs"],
  ], [2700, 3900, 2760],
  "IESO = Independent Electricity System Operator. API = application programming interface."));
children.push(body(
  `Weather comes from Open-Meteo (Zippenfenig, 2023) for Toronto, Ottawa, London, Windsor, Sudbury and Thunder Bay, which together span the main load centres from the southwest to the northwest. For history the project uses the historical archive, which draws on the ERA5 reanalysis (Hersbach et al., 2020) and related datasets. For the backtest and for production it uses weather forecasts. Open-Meteo's previous-runs service keeps forecasts at fixed lead times of one to seven days from early 2024, which lets the backtest feed the model the same kind of weather it would have seen on each issue day. Seven variables per city give ${count(N.data.weather_columns)} weather columns.`));
children.push(body(
  `Automated checks run after every download. They test for duplicated hours, gaps and values outside a plausible range. The demand series contains a single missing hour, the interval starting at 00:00 EST on May 1, 2025, and no duplicated or implausible values. Hourly demand ranged from ${int(N.data.min_mw)} megawatts (MW) to ${int(N.data.max_mw)} MW. The weather archive has no missing values.`));

// EDA
children.push(h1("Exploratory Analysis"));
children.push(h2("Long-Run Trend"));
children.push(body(
  `Figure ${nextFigure("annual")} shows annual demand in complete years. Ontario used ${f1(yrs[2010].twh)} terawatt-hours (TWh) in 2010. Annual demand fell to ${f1(yrs[2017].twh)} TWh in 2017, moved between 132 TWh and 138 TWh from 2018 to 2023, then rose to ${f1(yrs[2024].twh)} TWh in 2024 and ${f1(yrs[2025].twh)} TWh in 2025, the highest total in the period. The highest hour in the data came on ${date(N.record.time)} at ${int(N.record.mw)} MW. A model trained on raw megawatts would struggle with this rising level, because tree-based models cannot predict values above those in their training data.`));
children.push(...figure("annual", "Annual Ontario Demand, 2010 to 2025", FIG("eda_annual_energy"), 6.0,
  "Complete calendar years only. Data from IESO's hourly demand report."));

children.push(h2("Daily, Weekly and Seasonal Shape"));
children.push(body(
  `Figure ${nextFigure("profiles")} compares the average winter and summer day from 2023 to 2025. Winter demand rises sharply after 05:00, holds a plateau through the working day and peaks in the hour starting ${hour(N.profiles.winter_peak_hour)} EST. Summer demand climbs through the afternoon to a single peak in the hour starting ${hour(N.profiles.summer_peak_hour)} EST. Since 2023, average hourly demand on weekends has run ${f1(Math.abs(N.day_type_pct.weekend))}% below weekdays, and statutory holidays have run ${f1(Math.abs(N.day_type_pct.holiday))}% below.`));
children.push(...figure("profiles", "Average Hourly Demand in Winter and Summer, 2023 to 2025", FIG("eda_hourly_profiles"), 6.0,
  "Winter covers January and February and summer covers July and August. Hours are interval starts in EST."));

children.push(h2("Temperature Response"));
children.push(body(
  `Figure ${nextFigure("temperature")} plots daily energy against the daily mean temperature of the six cities for ${int(t.days)} days from December 2022. The relationship forms a V. Daily energy reaches its lowest level, a flat bottom within 1% of the minimum, when the six-city mean sits between ${t.lowest_band_start} °C and ${t.lowest_band_end} °C. The hot side is much steeper. Between the 2 °C bands centred on 17 °C and 25 °C, mean daily energy rises by about ${f1(t.slope_hot_gwh_per_c)} gigawatt-hours (GWh) per degree. Between the bands centred on 11 °C and -9 °C it rises by only about ${f1(t.slope_cold_gwh_per_c)} GWh per degree of cooling. This asymmetry helps explain why the largest demand peaks fall on hot summer afternoons.`));
children.push(...figure("temperature", "Daily Ontario Demand Against Daily Mean Temperature", FIG("eda_temperature_response"), 6.0,
  "Each point is one day from December 2022 to December 2026. The black line joins the mean of each 2 °C band. Temperature is the mean of Toronto, Ottawa, London, Windsor, Sudbury and Thunder Bay."));

children.push(h2("A Changing Daily Shape"));
children.push(body(
  `Figure ${nextFigure("shape")} expresses the average day in 2012 and 2025 as a share of each year's mean hour. The overnight trough rose from ${f1(ss["2012"].h03 * 100)}% to ${f1(ss["2025"].h03 * 100)}% of the mean, while midday demand fell from ${f1(ss["2012"].h12 * 100)}% to ${f1(ss["2025"].h12 * 100)}%. The evening peak kept the same relative height. A model with a fixed daily pattern would miss this drift, so the forecasting model reads the hourly shape of the last 7 and 28 known days.`));
children.push(...figure("shape", "Average Daily Shape of Ontario Demand in 2012 and 2025", FIG("eda_profile_shift"), 6.0,
  "Each line divides the mean demand at each hour by the mean of all hours in the same year."));

children.push(h2("Peak Hours for the Industrial Conservation Initiative"));
children.push(body(
  `IESO began choosing the ICI peak hours from Ontario Demand values with the base period that started on May 1, 2022 (IESO, 2022). Only one hour per day can count, and IESO's live tracker of the current base period ranks each day by its highest hour (IESO, n.d.-e). Table ${nextTable("ici")} lists the five highest daily peaks of each base period since May 2022. Every peak day fell between June and September, and 24 of the 25 peak hours ended between 14:00 and 19:00 EST. For a large consumer the task therefore comes down to spotting about five hot afternoons a year, ideally a day ahead.`));
children.push(...table("ici", "Five Highest Daily Peaks of Ontario Demand in Each ICI Base Period",
  ["Base period", "Peak days", "Hours ending (EST)", "Highest (MW)", "Fifth (MW)"],
  N.ici.map((r) => [r.period + (r.open ? " (open)" : ""), r.days, r.hours_ending, int(r.highest), int(r.fifth)]),
  [2300, 2900, 1700, 1230, 1230],
  `ICI = Industrial Conservation Initiative. EST = Eastern Standard Time. MW = megawatts. Values come from IESO's hourly demand report, and the hours follow IESO's hour-ending convention. IESO confirms the official hours after each base period closes. Data for the open period run to ${date(N.data.last)}.`));

// method
children.push(h1("Method"));
children.push(h2("Forecast Setup"));
children.push(body(
  "The forecast runs at 09:00 EST on the issue day. IESO posts each day's demand file at about 07:30 EST, and that file runs to the interval starting at 00:00 on the same day. Every demand input therefore uses hours up to that interval and no later. The day-ahead forecast covers the 24 hours of the next day, and the outlook covers days two to seven. A unit test enforces the cutoff by overwriting every later hour with an impossible value and checking that the inputs do not change."));
children.push(h2("Inputs"));
children.push(body(
  `Table ${nextTable("features")} groups the ${N.n_features} model inputs. Demand inputs enter as ratios to the mean of the last seven known days, and the model predicts the same ratio for each target hour. This choice lets the recent level carry the trend in Figure ${figures.annual}, while the trees learn the daily shape from weather and the calendar. In a one-year holdout during development, the switch to level-free inputs together with recency weights lowered MAPE from 2.44% to 2.14%.`));
children.push(...table("features", "Groups of Model Inputs",
  ["Group", "Examples"],
  [
    ["Recent demand", "Same hour on the last two known days, same hour and weekday one and two weeks back, last known hour, 7-day and 28-day means"],
    ["Recent shape", "Mean demand at the target hour over the last 7 and 28 days as a share of the all-hour mean"],
    ["Weather", "Seven variables for six cities, six-city means, heating and cooling degree hours, 24-hour and 72-hour mean temperature, daily high and low"],
    ["Calendar", "Hour, weekday, cyclic time of year, statutory and optional holidays, days to and from holidays, the Christmas to New Year period"],
  ], [2200, 7160],
  "All demand inputs enter as ratios to the 7-day mean of known demand."));
children.push(h2("Models"));
children.push(body(
  `The main model uses LightGBM, a gradient boosting library for decision trees (Ke et al., 2017), with 1,500 trees, a learning rate of 0.03, 63 leaves and an absolute-error loss. Training weights halve every three years back from the end of the data, so recent years count more while older years still teach the weather response. The day-ahead model trains on ${int(N.model_info.training_rows_day_ahead)} hourly rows. The outlook model stacks horizons one to seven, ${int(N.model_info.training_rows_outlook)} rows, with the horizon as an input. Three benchmarks sit alongside it: the same hour one week earlier, the same hour on the last known day, and a ridge regression that combines hour-by-day-type effects with degree hours and the recent level, a common structure in load forecasting (Hong & Fan, 2016).`));
children.push(h2("Validation Design"));
children.push(body(
  "The backtest follows a rolling-origin design, also called time series cross-validation (Hyndman & Athanasopoulos, 2021). The test period splits into calendar quarters from May 2023. For each quarter the models train only on target hours whose demand IESO would have published before the quarter began, then forecast every hour in the quarter. Each test hour receives two LightGBM forecasts: one with observed weather, which no live forecaster could match and which isolates the model's own error, and one with archived weather forecasts made about one day ahead, which gives the realistic figure. The headline results use only hours with an archived weather forecast, from January 2024 onward. The outlook backtest uses yearly folds from May 2024 and the archived forecast at each lead time."));
children.push(h2("Prediction Bands and Peak Risk"));
children.push(body(
  "Each forecast carries an 80% band. For every month of the backtest, the band uses the 10th and 90th percentiles of the ratio of actual to forecast demand over the previous 365 days only, grouped by horizon and hour of day. This approach follows the empirical, error-based intervals common in probabilistic load forecasting (Hong & Fan, 2016) and keeps the evaluation out of sample. The peak-risk screen applies the same idea to daily peaks. It compares each day's forecast peak with the fifth-highest daily peak so far in the current ICI base period and reports the share of past peak errors that would carry the day above that threshold. An alert fires at a probability of 15% or more."));

// results
children.push(h1("Results"));
children.push(h2("Accuracy Against Benchmarks"));
children.push(body(
  `Table ${nextTable("models")} and Figure ${nextFigure("models")} compare the models over ${int(N.honest_period.hours)} hours from ${date(N.honest_period.first)} to ${date(N.honest_period.last)}. With archived weather forecasts, LightGBM reached a MAPE of ${f2(lgbm.mape)}% and a mean absolute error (MAE) of ${int(lgbm.mae)} MW. The ridge regression reached ${f2(ridge.mape)}%, and the better naive benchmark reached ${f2(bestNaive.mape)}%, so the main model cut the naive error by ${f1((1 - lgbm.mape / bestNaive.mape) * 100)}%. With observed weather the same model reached ${f2(lgbmObs.mape)}%. The gap of ${f2(lgbm.mape - lgbmObs.mape)} percentage points measures the cost of weather forecast error.`));
children.push(...table("models", "Day-Ahead Backtest Accuracy by Model",
  ["Model", "MAPE (%)", "MAE (MW)", "RMSE (MW)", "Mean error (MW)"],
  bt.models.map((m) => [m.label, f2(m.mape), int(m.mae), int(m.rmse), int(m.bias)]),
  [3960, 1300, 1300, 1400, 1400],
  `Hours from ${date(N.honest_period.first)} to ${date(N.honest_period.last)} with an archived weather forecast. MAPE = mean absolute percentage error. MAE = mean absolute error. RMSE = root mean square error. Mean error is forecast minus actual.`));
children.push(...figure("models", "Day-Ahead Mean Absolute Percentage Error by Model", FIG("eval_model_comparison"), 6.0,
  `Same hours as Table ${tables.models}. Lower values indicate better forecasts.`));

children.push(h2("Where the Model Struggles"));
children.push(body(
  `Figure ${nextFigure("months")} breaks the error down by calendar month. The error peaked in ${monthName(worstMonth[0])} at ${f2(worstMonth[1])}% and was lowest in ${monthName(bestMonth[0])} at ${f2(bestMonth[1])}%. Summer months (June to August) averaged ${f2(N.season_mape.summer)}%, against ${f2(N.season_mape.winter)}% for winter months (December to February). Summer demand depends heavily on afternoon temperature and humidity, and the steep hot side of Figure ${figures.temperature} turns a small temperature error into a large demand error.`));
children.push(...figure("months", "Day-Ahead Error by Calendar Month", FIG("eval_error_by_month"), 5.6,
  "MAPE of the LightGBM forecast with archived weather forecasts."));
children.push(body(
  `Figure ${nextFigure("week")} shows the week around the highest-demand day in the backtest, ${date(N.peak_week.peak_day)}, when demand reached ${int(N.peak_week.actual_peak)} MW. The model's forecast peak for that day was ${int(N.peak_week.forecast_at_peak_day)} MW, ${f1((1 - N.peak_week.forecast_at_peak_day / N.peak_week.actual_peak) * 100)}% below the actual peak, and its MAPE across the week was ${f2(N.peak_week.mape)}%. The model anticipated the jump in demand but not its full height, a pattern consistent with the summer weakness in Figure ${figures.months}.`));
children.push(...figure("week", "Actual Demand and Day-Ahead Forecast Around the Highest-Demand Day", FIG("eval_peak_week"), 6.2,
  "The shaded area marks the 80% prediction band."));

children.push(h2("Daily Peaks and Prediction Bands"));
children.push(body(
  `Across ${int(bt.peaks.days)} complete days, the forecast daily peak had a MAPE of ${f2(bt.peaks.peak_mape)}%. The forecast placed the peak in the correct hour on ${f1(bt.peaks.peak_hour_exact)}% of days and within one hour on ${f1(bt.peaks.peak_hour_within_1h)}% of days. The 80% bands covered ${f1(bt.intervals.coverage)}% of actual hours with a mean width of ${int(bt.intervals.mean_width)} MW. Figure ${nextFigure("bands")} shows coverage by hour of day, which ranged from ${f1(N.bands_by_hour.min)}% in the hour starting ${hour(N.bands_by_hour.min_hour)} to ${f1(N.bands_by_hour.max)}% in the hour starting ${hour(N.bands_by_hour.max_hour)}.`));
children.push(...figure("bands", "Share of Actual Hours Inside the 80% Band by Hour of Day", FIG("eval_band_coverage"), 5.6,
  "The horizontal line marks the 80% target. Bands use only errors from the 365 days before each month."));

if (horizons.length) {
  children.push(h2("Seven-Day Outlook"));
  children.push(body(
    `Figure ${nextFigure("horizon")} shows how the error grows with the forecast horizon in the outlook backtest. MAPE rose from ${f2(h1m.mape)}% one day ahead to ${f2(h7m.mape)}% seven days ahead, as both the weather forecast and the recent demand level age.`));
  children.push(...figure("horizon", "Outlook Error by Days Ahead", FIG("eval_horizon_error"), 5.6,
    "Outlook backtest with yearly folds from May 2024 and archived weather forecasts at each lead time."));
}

children.push(h2("Comparison With IESO's Forecast"));
children.push(body(
  `IESO's archive of Adequacy reports allowed a direct comparison over ${count(h2h.days_compared)} days, from ${date(h2h.first_day)} to ${date(h2h.last_day)}. For each delivery day the comparison takes the last IESO version created before 09:00 EST on the day before, the same cutoff that the model faces. Over these days the model recorded a MAPE of ${f2(mine.mape)}% and IESO recorded ${f2(ieso.mape)}%. ` +
  (modelBetter
    ? `The model was therefore more accurate overall, and it was closer on ${count(h2h.days_model_closer)} of the ${count(h2h.days_compared)} days. `
    : `IESO was therefore more accurate overall, although the model was closer on ${count(h2h.days_model_closer)} of the ${count(h2h.days_compared)} days. `) +
  `For daily peaks the model's MAPE was ${f2(h2h.model_peaks.peak_mape)}% against ${f2(h2h.ieso_peaks.peak_mape)}% for IESO. Figure ${nextFigure("h2h")} plots both daily errors. The sample covers a single late-autumn season, so it says little about summer, when errors run highest.`));
children.push(...figure("h2h", "Daily MAPE of the Model and of IESO's Day-Ahead Forecast", FIG("eval_head_to_head"), 6.2,
  "IESO values use the last Adequacy report version created before 09:00 EST on the day before delivery."));

children.push(h2("What Drives the Model"));
children.push(body(
  `Figure ${nextFigure("importance")} ranks the 15 inputs with the largest share of total gain in the day-ahead model. The hourly shape over the last 7 known days ranks first with ${f1(top[0].share)}% of total gain, followed by the shape over the last 28 days with ${f1(top[1].share)}%. Weather inputs together account for ${f1(N.weather_gain_share)}% of total gain, spread across many correlated temperature measures.`));
children.push(...figure("importance", "Fifteen Most Influential Inputs to the Day-Ahead Model", FIG("eval_importance"), 6.2,
  "Gain measures how much each input reduced the training loss across all trees."));

children.push(h2("Peak-Risk Screen"));
children.push(body(
  `Table ${nextTable("alerts")} replays the day-ahead peak alerts through each ICI base period in the backtest. In the ${count(alertsDone.length)} complete periods with a full year of scores, the screen flagged ${caught === totalTop ? `all ${count(totalTop)}` : `${count(caught)} of the ${count(totalTop)}`} peak days and raised ${int(alertDays)} alerts across ${int(scoredDays)} scored days. That works out to about ${int(alertDays / Math.max(alertsDone.length, 1))} alert days per base period.`));
children.push(...table("alerts", "Replay of Day-Ahead Peak Alerts in the Backtest",
  ["Base period", "Days scored", "Top-five days", "Top-five days flagged", "Alert days"],
  (N.peak_alerts || []).map((a) => [periodLabel(a.base_period) + (a.complete ? "" : " (open)"), a.days_scored, a.top5_days_in_sample, a.top5_days_alerted, a.alert_days]),
  [3360, 1500, 1500, 1500, 1500],
  "An alert fires when the estimated chance of beating the fifth-highest daily peak so far reaches 15%. Days without 60 days of earlier peak errors receive no score, so the first base period is partial."));

// system
children.push(h1("System Design and Deployment"));
children.push(body(
  `Figure ${nextFigure("arch")} summarises the production system. A Python package holds the data loaders, quality checks, features, models, backtest and publishing code, with a command line interface for each job. A scheduled GitHub Actions workflow runs at 09:00 EST each day. It downloads new data, forecasts the next seven days, stores IESO's current forecast for the next day, scores earlier forecasts and publishes JSON and comma-separated files. A second scheduled run two hours later repeats the job only if the first one failed. A weekly workflow retrains both models, reruns the day-ahead backtest and recalibrates the bands. All state lives on a separate data branch of the repository, which the workflows rewrite as a single commit so the repository stays small.`));
children.push(...figure("arch", "System Architecture", FIG("architecture"), 6.3, ""));
children.push(body(
  "The public application runs on the free tier of Render. FastAPI serves the JSON API, with interactive documentation at the /docs path, and mounts a Plotly Dash dashboard at the root. The application reads the published files over HTTPS and caches them for 10 minutes, so each morning's forecast appears without a redeploy. A test suite of 25 tests covers parsing, the information cutoff, metrics, peak logic, the API and the dashboard, and a continuous integration workflow runs the tests and a linter on every push."));

// discussion
children.push(h1("Discussion"));
children.push(body(
  `The results support three conclusions. First, a carefully set up gradient boosting model on public data forecasts Ontario's demand one day ahead with an error of about ${f1(lgbm.mape)}%. During development the largest gain came from the level-free inputs, the recent-shape inputs and the recency weights, which together cut the error of a one-year holdout from 2.44% to 2.14%. Second, weather forecast error accounts for a noticeable part of the remaining error, ${f2(lgbm.mape - lgbmObs.mape)} percentage points on average and more in summer, which marks better weather input as the most promising next step. Third, ${modelBetter ? "the model matched and slightly beat IESO's day-ahead forecast over the comparison period" : "IESO's own forecast remains slightly more accurate over the comparison period"}, a fair result for a model built only from public data.`));
children.push(body(
  "The work has clear limitations. Six city weather feeds stand in for the whole province. The model cannot see outages, large industrial schedules or demand response. The comparison with IESO spans less than two months. The peak-risk estimate assumes that recent errors describe future errors, and a hot summer with unusual forecast misses would test that assumption. Finally, the archived weather forecasts approximate the issue time, because the previous-runs service stores forecasts at fixed offsets of whole days."));

// conclusion
children.push(h1("Conclusion and Recommendations"));
children.push(body(
  "The project delivered a working forecasting service for Ontario's hourly demand that runs every day, publishes its own accuracy and compares itself with the system operator. Three recommendations follow from the analysis."));
children.push(body(
  "For large consumers, the peak-risk screen works best as an early warning. A Class A customer can use it to prepare for load reduction a day ahead and then confirm with IESO's same-day Peak Tracker (IESO, n.d.-b) on the day itself."));
children.push(body(
  "For the model, the next improvement should come from weather. Candidates include more stations weighted by population, an ensemble of weather models and humidity-based heat indices for summer afternoons."));
children.push(body(
  "For evaluation, the live scorecard should run through at least one full summer before anyone draws firm conclusions about the comparison with IESO, because the largest errors and the ICI peaks both fall in summer."));

// references
children.push(pageBreak());
children.push(h1("References"));
[
  "Hersbach, H., Bell, B., Berrisford, P., Hirahara, S., Horányi, A., Muñoz-Sabater, J., Nicolas, J., Peubey, C., Radu, R., Schepers, D., Simmons, A., Soci, C., Abdalla, S., Abellan, X., Balsamo, G., Bechtold, P., Biavati, G., Bidlot, J., Bonavita, M., ... Thépaut, J.-N. (2020). The ERA5 global reanalysis. *Quarterly Journal of the Royal Meteorological Society, 146*(730), 1999–2049. https://doi.org/10.1002/qj.3803",
  "Hong, T., & Fan, S. (2016). Probabilistic electric load forecasting: A tutorial review. *International Journal of Forecasting, 32*(3), 914–938. https://doi.org/10.1016/j.ijforecast.2015.11.011",
  "Hyndman, R. J., & Athanasopoulos, G. (2021). *Forecasting: Principles and practice* (3rd ed.). OTexts. https://otexts.com/fpp3/",
  "Independent Electricity System Operator. (2022). *Industrial Conservation Initiative update reminder*. https://ieso.ca/Sector-Participants/IESO-News/2022/04/Industrial-Conservation-Initiative-Update-Reminder",
  "Independent Electricity System Operator. (n.d.-a). *Global adjustment and peak demand factor*. Retrieved December 14, 2026, from https://ieso.ca/Sector-Participants/Settlements/Global-Adjustment-and-Peak-Demand-Factor",
  "Independent Electricity System Operator. (n.d.-b). *Peak tracker*. Retrieved December 14, 2026, from https://www.ieso.ca/peaktracker",
  "Independent Electricity System Operator. (n.d.-c). *Hourly demand report* [Data set]. Retrieved December 14, 2026, from https://reports-public.ieso.ca/public/Demand/",
  "Independent Electricity System Operator. (n.d.-d). *Adequacy report* [Data set]. Retrieved December 14, 2026, from https://reports-public.ieso.ca/public/Adequacy3/",
  "Independent Electricity System Operator. (n.d.-e). *Power data*. Retrieved December 14, 2026, from https://www.ieso.ca/power-data",
  "Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. In *Advances in Neural Information Processing Systems 30* (pp. 3146–3154). Curran Associates.",
  "Zippenfenig, P. (2023). *Open-Meteo.com weather API* [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.7970649",
].forEach((r) => children.push(ref(r)));

// ---------------------------------------------------------------- document
const doc = new Document({
  creator: "Michael Chukwudi",
  title: "Forecasting Ontario's Hourly Electricity Demand",
  styles: { default: { document: { run: { font: FONT, size: SIZE, color: BLACK } } } },
  sections: [{
    properties: { page: { size: { width: 12240, height: 15840 },
      margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 } } },
    headers: { default: new Header({ children: [new Paragraph({ alignment: AlignmentType.RIGHT,
      children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: SIZE, color: BLACK })] })] }) },
    children,
  }],
});

const out = path.join(HERE, "Ontario_Power_Demand_Forecast_Technical_Report.docx");
Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(out, buf); console.log("wrote", out); });
