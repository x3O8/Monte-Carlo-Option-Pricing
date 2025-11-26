package com.yourorg.option;

import java.io.File;
import java.io.FileWriter;
import java.io.IOException;
import java.util.List;
import java.util.Map;

/**
 * Writes a standalone HTML with Chart.js showing:
 *  - Stock price actual vs predictor
 *  - Option prices: MC vs Black-Scholes with MC-SE shaded band
 *  - Per-row speedup chart and summary metrics
 */
public class ResultsWriter {

    public static void writeStandaloneHtml(
            String outFile,
            String symbol,
            List<Long> times,
            List<Double> actualPrices,
            List<Double> stockPred,
            List<Double> mcPred,
            List<Double> mcSE,
            List<Double> bsPred,
            List<Double> baselineSecPerRow,
            List<Double> parallelSecPerRow,
            List<Double> perRowSpeedup,
            Map<String, Object> summary
    ) throws IOException {

        File out = new File(outFile);
        out.getParentFile().mkdirs();
        try (FileWriter w = new FileWriter(out)) {
            w.write("<!doctype html>\n<html>\n<head>\n<meta charset='utf-8'/>\n");
            w.write("<title>Results - " + symbol + "</title>\n");
            w.write("<script src='https://cdn.jsdelivr.net/npm/chart.js'></script>\n");
            w.write("<style>body{font-family:Arial,Helvetica,sans-serif;margin:18px;} .box{margin-bottom:20px;padding:12px;border:1px solid #ddd;border-radius:6px;} table{border-collapse:collapse;} td,th{padding:6px;border:1px solid #ccc}</style>\n");
            w.write("</head>\n<body>\n");
            w.write("<h1>Results for " + symbol + "</h1>\n");

            // Summary
            w.write("<div class='box'><h3>Summary</h3><pre>" + summaryToHtml(summary) + "</pre></div>\n");

            // Stock chart
            w.write("<div class='box'><h3>Stock price: Actual vs Predictor</h3>");
            w.write("<canvas id='stockChart' width='1200' height='300'></canvas></div>\n");

            // Option chart with MC-SE band
            w.write("<div class='box'><h3>Option price: MC vs Black-Scholes (MC ± 1.96*SE shaded)</h3>");
            w.write("<canvas id='optionChart' width='1200' height='300'></canvas></div>\n");

            // Speedup chart
            w.write("<div class='box'><h3>Per-row speedup (baseline / parallel) and timings</h3>");
            w.write("<canvas id='speedupChart' width='1200' height='250'></canvas></div>\n");

            // Sample rows
            w.write("<div class='box'><h3>Sample rows (first 40)</h3>\n<table>\n");
            w.write("<tr><th>#</th><th>time</th><th>actual</th><th>stock_pred</th><th>mc_pred</th><th>mc_se</th><th>bs_pred</th></tr>\n");
            int n = Math.min(actualPrices.size(), 40);
            for (int i = 0; i < n; i++) {
                w.write("<tr><td>" + (i + 1) + "</td><td>" + times.get(i) + "</td><td>" + safeD(actualPrices, i) + "</td><td>" + safeD(stockPred, i) + "</td><td>" + safeD(mcPred, i) + "</td><td>" + safeD(mcSE, i) + "</td><td>" + safeD(bsPred, i) + "</td></tr>\n");
            }
            w.write("</table></div>\n");

            // Data arrays
            w.write("<script>\n");
            w.write("const labels = " + toJsArray(times) + ";\n");
            w.write("const actual = " + toJsArrayD(actualPrices) + ";\n");
            w.write("const stockPred = " + toJsArrayD(stockPred) + ";\n");
            w.write("const mcPred = " + toJsArrayD(mcPred) + ";\n");
            w.write("const mcSE = " + toJsArrayD(mcSE) + ";\n");
            w.write("const bsPred = " + toJsArrayD(bsPred) + ";\n");
            w.write("const baselineSec = " + toJsArrayD(baselineSecPerRow) + ";\n");
            w.write("const parallelSec = " + toJsArrayD(parallelSecPerRow) + ";\n");
            w.write("const speedup = " + toJsArrayD(perRowSpeedup) + ";\n");

            // stock chart config
            w.write("const ctxStock = document.getElementById('stockChart').getContext('2d');\n");
            w.write("const stockCfg = {\n type: 'line', data: { labels: labels, datasets: [\n");
            w.write("{ label: 'Actual price', data: actual, borderColor: 'rgb(0,123,255)', fill:false, pointRadius:0, borderWidth:1.5 },\n");
            w.write("{ label: 'One-step predictor', data: stockPred, borderColor: 'rgb(255,159,64)', fill:false, pointRadius:0, borderWidth:1.2, borderDash:[4,2] }\n");
            w.write("]}, options: { animation:false, responsive:true, scales:{ x: { display:false }, y: { display:true, title:{display:true, text:'price'} } } } };\n");
            w.write("new Chart(ctxStock, stockCfg);\n");

            // option chart (MC, MC ± 1.96*SE shaded, BS)
            w.write("const ctxOption = document.getElementById('optionChart').getContext('2d');\n");
            // build band: upper and lower arrays
            w.write("const mcUpper = mcPred.map((v,i) => (v==null||mcSE[i]==null)?null:(v + 1.96*mcSE[i]));\n");
            w.write("const mcLower = mcPred.map((v,i) => (v==null||mcSE[i]==null)?null:(v - 1.96*mcSE[i]));\n");

            w.write("const optionData = { labels: labels, datasets: [\n");
            // shaded area via two datasets and fill:'-1'
            w.write("{ label: 'MC upper', data: mcUpper, borderWidth:0, pointRadius:0, fill:false, borderColor:'rgba(0,0,0,0)' },\n");
            w.write("{ label: 'MC', data: mcPred, borderColor: 'rgb(220,53,69)', fill:'-1', backgroundColor:'rgba(220,53,69,0.08)', pointRadius:0, borderWidth:1.2 },\n");
            w.write("{ label: 'MC lower (invisible)', data: mcLower, borderWidth:0, pointRadius:0, borderColor:'rgba(0,0,0,0)' },\n");
            w.write("{ label: 'Black-Scholes', data: bsPred, borderColor: 'rgb(40,167,69)', fill:false, pointRadius:0, borderWidth:1.2 }\n");
            w.write("]};\n");
            w.write("const optionCfg = { type:'line', data: optionData, options: { animation:false, responsive:true, scales:{ x:{ display:false }, y:{ title:{display:true, text:'option price'} } } } };\n");
            w.write("new Chart(ctxOption, optionCfg);\n");

            // speedup chart
            w.write("const ctxSpeed = document.getElementById('speedupChart').getContext('2d');\n");
            w.write("const speedCfg = { type:'line', data: { labels: labels, datasets: [\n");
            w.write("{ label:'per-row speedup (baseline/parallel)', data: speedup, borderColor:'rgb(102,16,242)', fill:false, pointRadius:0, borderWidth:1.2 },\n");
            w.write("{ label:'baseline sec (sample)', data: baselineSec, borderColor:'rgb(0,123,255)', fill:false, pointRadius:0, borderWidth:0.8, hidden:true },\n");
            w.write("{ label:'parallel sec (sample)', data: parallelSec, borderColor:'rgb(40,167,69)', fill:false, pointRadius:0, borderWidth:0.8, hidden:true }\n");
            w.write("]}, options:{ animation:false, responsive:true, scales:{ x:{ display:false }, y:{ title:{display:true,text:'speedup or seconds'} } } } };\n");
            w.write("new Chart(ctxSpeed, speedCfg);\n");

            w.write("</script>\n");

            w.write("</body>\n</html>\n");
        }
        System.out.println("Wrote results HTML -> " + out.getAbsolutePath());
    }

    private static String safeD(List<Double> a, int i) {
        if (a == null || i >= a.size()) return "";
        Double v = a.get(i);
        return (v == null || v.isNaN()) ? "" : String.format("%.6f", v);
    }

    private static String summaryToHtml(Map<String, Object> summary) {
        if (summary == null) return "{}";
        StringBuilder sb = new StringBuilder();
        summary.forEach((k, v) -> sb.append(k).append(": ").append(v).append("\n"));
        return sb.toString();
    }

    private static String toJsArray(java.util.List<Long> list) {
        StringBuilder sb = new StringBuilder();
        sb.append("[");
        for (int i = 0; i < list.size(); i++) {
            sb.append(list.get(i));
            if (i < list.size() - 1) sb.append(",");
        }
        sb.append("]");
        return sb.toString();
    }

    private static String toJsArrayD(java.util.List<Double> list) {
        StringBuilder sb = new StringBuilder();
        sb.append("[");
        if (list != null) {
            for (int i = 0; i < list.size(); i++) {
                Double v = list.get(i);
                if (v == null || v.isNaN()) sb.append("null");
                else sb.append(v);
                if (i < list.size() - 1) sb.append(",");
            }
        }
        sb.append("]");
        return sb.toString();
    }
}
