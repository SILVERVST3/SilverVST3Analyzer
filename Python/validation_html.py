"""Offline, self-contained validation summary (no external scripts)."""
from html import escape
import math

def fmt(value, digits=4):
    return "N/A" if value is None else f"{value:.{digits}f}"

def percent(value):
    return fmt(100*value if value is not None else None)+"%"

def render(fidelity,model_report):
    title=escape(str(fidelity.get("plugin_identifier","Silver model")))
    selected=escape(str(fidelity.get("model_kind","unknown")))
    esr=fidelity.get("esr")
    residual=10*math.log10(max(esr,1e-30)) if esr is not None else None
    trials=model_report.get("bass_refinement_trials",[])
    trial_rows=[]
    for r in trials:
        trial_rows.append("<tr><td>"+fmt(r["weight"],0)+"</td><td>"+str(r["taps"])+
            "</td><td>"+str(r["latency_samples"])+"</td><td>"+percent(r.get("esr"))+
            "</td><td>"+percent(r.get("bass_esr"))+"</td><td>"+
            ("Baseline" if "eligible" not in r else "Eligible" if r["eligible"] else "Rejected")+"</td></tr>")
    hybrid_rows=[]
    for r in model_report.get("hybrid_trials",[]):
        hybrid_rows.append("<tr><td>"+", ".join(str(f) for f in r["cutoffs_hz"])+"</td><td>"+
            percent(r["esr"])+"</td><td>"+percent(r["bass_esr"])+"</td><td>"+
            ("Eligible" if r["eligible"] else "Rejected")+"</td></tr>")
    hybrid_table=('<h2>Parallel FIR/IIR candidates</h2><table><thead><tr><th>Poles (Hz)</th><th>Global ESR</th><th>20–160 Hz ESR</th><th>Guard</th></tr></thead><tbody>'+''.join(hybrid_rows)+'</tbody></table>') if hybrid_rows else ''
    residual_rows=[]
    for r in model_report.get("residual_trials",[]):
        residual_rows.append("<tr><td>"+escape(str(r["method"]))+"</td><td>"+
            percent(r["esr"])+"</td><td>"+percent(r["bass_esr"])+"</td><td>"+
            ("Eligible" if r["eligible"] else "Rejected")+"</td></tr>")
    residual_table=('<h2>Nonlinear residual candidates</h2><table><thead><tr><th>Method</th><th>Global ESR</th><th>20–160 Hz ESR</th><th>Guard</th></tr></thead><tbody>'+''.join(residual_rows)+'</tbody></table>') if residual_rows else ''
    sections=[]
    for i,case in enumerate(fidelity.get("validation_cases",[])):
        for c in case["metrics"]["channels"]:
            bands=[]
            for band in c["spectrum"]["bands"]:
                d=band["candidate_minus_reference_db"]
                # Centered signed bars. Scale limited to +/- 3 dB; numeric values remain exact.
                left=50+min(0,max(-50,(d or 0)/3*50))
                width=min(50,abs(d or 0)/3*50)
                bar="" if d is None else f'<span class="bar" style="left:{left:.3f}%;width:{width:.3f}%"></span>'
                bands.append(f'<tr><td>{band["low_hz"]}–{band["high_hz"]} Hz</td><td><div class="track">{bar}</div></td><td>{fmt(d,3)}</td></tr>')
            sections.append(f'<h3>Validation case {i+1}, channel {c["channel"]+1}</h3>'+
                f'<p>RMS difference: {fmt(c["rms_delta_db"],3)} dB · Phase RMS: {fmt(c["spectrum"]["phase_rms_deg"],3)}° · Reference peak: {fmt(c["reference_peak_dbfs"],2)} dBFS</p>'+
                '<table><thead><tr><th>Band</th><th>Relative output energy (±3 dB scale)</th><th>Difference (dB)</th></tr></thead><tbody>'+''.join(bands)+'</tbody></table>')
    return '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Silver Analyzer validation</title><style>
body{background:#181c23;color:#e4e8ef;font:16px system-ui,sans-serif;max-width:1000px;padding:24px;margin:auto}
h1,h2,h3{font-weight:600}small,p{color:#b9c4d2}table{border-collapse:collapse;width:100%;margin:12px 0 24px}
td,th{padding:8px;border-bottom:1px solid #394351;text-align:left;font-variant-numeric:tabular-nums}
.track{height:14px;position:relative;background:#252d38;border-radius:3px}.track:before{content:"";position:absolute;left:50%;width:1px;height:100%;background:#a9b3be}
.bar{position:absolute;height:100%;background:#81b7d0;border-radius:2px} .summary{padding:18px;background:#252d38;border-radius:8px}
</style><h1>Silver Analyzer — validation</h1>'''+f'<p>{title}</p><div class="summary"><strong>{selected}</strong><p>ESR: {percent(esr)} · Residual/reference: {fmt(residual,2)} dB · RMSE: {fmt(fidelity.get("rmse"),6)} · Model latency: {fidelity.get("model_latency_samples",0)} samples</p></div>'+(
    '<h2>Bass refinement trials</h2><table><thead><tr><th>Weight</th><th>Taps</th><th>Latency</th><th>Global ESR</th><th>20–160 Hz ESR</th><th>Guard</th></tr></thead><tbody>'+''.join(trial_rows)+'</tbody></table>' if trials else '')+hybrid_table+residual_table+''.join(sections)+'<p>Validation split reused for selection. These are output-energy comparisons, not transfer functions, listening scores, independent test results, or compiled VST3 measurements.</p></html>'
