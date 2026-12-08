import sqlite3
import json
import re
import argparse
import statistics
import os

def compute_scores(run_id, db_path="slr_runs.db"):
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    
    cursor.execute("SELECT pmid, title, extracted_data FROM papers WHERE run_id=? AND screening_decision='include'", (run_id,))
    papers = cursor.fetchall()
    
    if not papers:
        print(f"No se encontraron papers incluidos para el run {run_id}")
        return

    lines = [f"# Reporte de Calidad TEC - Run {run_id}\n"]
    lines.append("| PMID | Título | TC1 | TC2 | TC3 | TC4 | TC5 | TC6 | TC7 | TC8 | TC9 | Total | Normalizado |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    
    scores = []
    
    for p in papers:
        ed = json.loads(p["extracted_data"])
        row_scores = []
        total = 0
        parsed = 0
        
        for i in range(1, 10):
            key = next((k for k in ed.keys() if k.startswith(f"TC{i}_")), None)
            val_str = "?"
            if key and isinstance(ed[key], str):
                match = re.match(r"^\s*([0-2])", ed[key])
                if match:
                    val = int(match.group(1))
                    row_scores.append(str(val))
                    total += val
                    parsed += 1
                    continue
            row_scores.append(val_str)
            
        if parsed > 0:
            normalized = (total / 18) * 100
            scores.append(normalized)
            title_short = (p["title"] or "")[:40] + "..."
            lines.append(f"| {p['pmid']} | {title_short} | {' | '.join(row_scores)} | {total}/9 | {normalized:.1f}/100 |")
            print(f"PMID: {p['pmid']} | Bruto (Campos evualados vs total): {total}/9 | Normalizado: {normalized:.1f}/100")
        else:
            lines.append(f"| {p['pmid']} | {p['title'][:40]}... | {' | '.join(row_scores)} | N/A | N/A |")

    if scores:
        stats = (
            f"\n## Estadísticas Agregadas\n"
            f"- **Papers evaluados:** {len(scores)}\n"
            f"- **Promedio:** {statistics.mean(scores):.1f}/100\n"
            f"- **Mediana:** {statistics.median(scores):.1f}/100\n"
            f"- **Desviación Estándar:** {statistics.stdev(scores):.1f}\n" if len(scores) > 1 else ""
            f"- **Mínimo:** {min(scores):.1f}/100\n"
            f"- **Máximo:** {max(scores):.1f}/100\n"
        )
        lines.append(stats)
        print(stats)

    # Guardar el reporte en la carpeta de outputs
    run_dir = os.path.join("outputs", run_id)
    os.makedirs(run_dir, exist_ok=True)
    report_path = os.path.join(run_dir, "tec_report.md")
    
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    
    print(f"\n✅ Reporte guardado exitosamente en: {report_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calcular scoring TEC")
    parser.add_argument("run_id", help="ID de la corrida")
    args = parser.parse_args()
    
    compute_scores(args.run_id)