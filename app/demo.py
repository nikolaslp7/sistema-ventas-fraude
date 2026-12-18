"""Página de demostración (/demo) para mostrar el sistema en la sustentación.

Usa los mismos endpoints protegidos de la API; las claves se escriben en la página
y no se guardan en el servidor. /demo/metricas evalúa el modelo cargado sobre
data/test.csv (datos sintéticos) y devuelve la matriz de confusión real.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from fastapi import APIRouter, HTTPException, Request, status
from fastapi.responses import HTMLResponse

router = APIRouter(tags=["Demo"])

TEST_CSV = Path(__file__).resolve().parent.parent / "data" / "test.csv"

PAGINA = """<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Demo - Detección de fraude en pagos v1.0.0</title>
<style>
body{font-family:Arial,sans-serif;max-width:1100px;margin:20px auto;padding:0 12px;color:#111}
h1{font-size:22px} h2{font-size:17px;margin-top:26px;border-bottom:1px solid #999;padding-bottom:4px}
table{border-collapse:collapse;width:100%;font-size:13px} th,td{border:1px solid #888;padding:4px 6px;text-align:left}
input,select,button{font-size:14px;padding:4px 6px;margin:2px} .fila{display:flex;flex-wrap:wrap;gap:6px;align-items:center}
.ok{font-weight:bold;color:#0a6b1f}.alerta{font-weight:bold;color:#b00020}
.nota{font-size:12px;color:#444} pre{background:#f3f3f3;padding:8px;overflow:auto;font-size:12px}
</style></head><body>
<h1>Sistema de ventas con detección de fraude en pagos (v1.0.0)</h1>
<p class="nota">Datos sintéticos. Sin pagos ni tarjetas reales. Estado del servicio: <span id="salud">...</span></p>

<h2>1. Credenciales</h2>
<div class="fila">
 <label>Clave operador <input id="kop" type="password" size="22"></label>
 <label>Clave revisor <input id="krev" type="password" size="22"></label>
 <span class="nota">Se usan solo desde este navegador (cabecera X-API-Key).</span>
</div>

<h2>2. Registrar y evaluar una venta (F01 a F04)</h2>
<div class="fila">
 <button onclick="preset('normal')">Pago normal</button>
 <button onclick="preset('sospechoso')">Pago sospechoso</button>
 <button onclick="preset('invalido')">Dato inválido</button>
</div>
<div class="fila">
 <label>Referencia <input id="ref" size="10" value="DEMO-001"></label>
 <label>Monto <input id="monto" size="8"></label>
 <label>Hora (0-23) <input id="hora" size="3"></label>
 <label>Intentos 1h <input id="int" size="3"></label>
 <label>Distancia km <input id="dist" size="6"></label>
 <label>Dispositivo nuevo <select id="disp"><option>0</option><option>1</option></select></label>
 <label>País distinto <select id="pais"><option>0</option><option>1</option></select></label>
 <button onclick="enviar()">Enviar</button>
</div>
<pre id="resp">Sin envíos todavía.</pre>

<h2>3. Transacciones registradas (F05)</h2>
<button onclick="cargarTx()">Actualizar</button>
<table id="tx"><thead><tr><th>ID</th><th>Referencia</th><th>Monto</th><th>Hora</th><th>Prob. fraude</th><th>Umbral</th><th>Estado</th><th>Alerta</th></tr></thead><tbody></tbody></table>

<h2>4. Alertas (F06)</h2>
<button onclick="cargarAl()">Actualizar</button>
<table id="al"><thead><tr><th>ID</th><th>Transacción</th><th>Score</th><th>Estado de revisión</th><th>Revisado por</th><th>Acción</th></tr></thead><tbody></tbody></table>

<h2>5. Evaluación del modelo sobre datos de prueba (RNF-01 y RNF-02)</h2>
<button onclick="metricas()">Calcular</button>
<pre id="met">Pulse Calcular.</pre>
<p class="nota">Se calcula al momento con el modelo desplegado y data/test.csv. No es una medición con pagos reales.</p>

<script>
const $=id=>document.getElementById(id);
const hdr=k=>({"X-API-Key":$(k).value,"Content-Type":"application/json"});
function preset(t){
 const p={normal:["ORD-1001",45.5,14,0,3.2,0,0],sospechoso:["ORD-9999",4800,3,7,3500,1,1],invalido:["ORD-ERR",-15,14,0,3.2,0,0]}[t];
 $("ref").value=p[0];$("monto").value=p[1];$("hora").value=p[2];$("int").value=p[3];$("dist").value=p[4];$("disp").value=p[5];$("pais").value=p[6];
}
async function enviar(){
 const body={referencia_venta:$("ref").value||null,moneda:"USD",monto:Number($("monto").value),hora_dia:Number($("hora").value),
  intentos_previos_1h:Number($("int").value),distancia_km:Number($("dist").value),es_dispositivo_nuevo:Number($("disp").value),pais_distinto:Number($("pais").value)};
 try{const r=await fetch("/transacciones",{method:"POST",headers:hdr("kop"),body:JSON.stringify(body)});
  const j=await r.json();$("resp").textContent="HTTP "+r.status+"\\n"+JSON.stringify(j,null,2);
  if(r.status==201){cargarTx();if($("krev").value)cargarAl();}
 }catch(e){$("resp").textContent="Error de red: "+e;}
}
function fila(tb,celdas){const tr=document.createElement("tr");celdas.forEach(c=>{const td=document.createElement("td");
 if(c instanceof Node)td.appendChild(c);else td.textContent=c===null?"":String(c);tr.appendChild(td);});tb.appendChild(tr);}
function marca(t){const s=document.createElement("span");s.textContent=t;s.className=t==="APROBADO"?"ok":"alerta";return s;}
async function cargarTx(){
 const r=await fetch("/transacciones?limit=50",{headers:hdr("kop")});const tb=$("tx").tBodies[0];tb.innerHTML="";
 if(!r.ok){fila(tb,["HTTP "+r.status,"","","","","","",""]);return;}
 (await r.json()).forEach(t=>fila(tb,[t.id,t.referencia_venta,t.monto,t.hora_dia,t.probabilidad_fraude,t.umbral_usado,marca(t.estado),t.alerta_id]));
}
async function revisar(id,estado){
 const r=await fetch("/alertas/"+id+"/revisar",{method:"PATCH",headers:hdr("krev"),body:JSON.stringify({estado_revision:estado,comentario_revision:"Revisión desde la demo"})});
 if(!r.ok)alert("HTTP "+r.status);cargarAl();
}
async function cargarAl(){
 const r=await fetch("/alertas?limit=50",{headers:hdr("krev")});const tb=$("al").tBodies[0];tb.innerHTML="";
 if(!r.ok){fila(tb,["HTTP "+r.status,"","","","",""]);return;}
 (await r.json()).forEach(a=>{const d=document.createElement("span");
  [["CONFIRMADA_FRAUDE","Confirmar fraude"],["DESCARTADA","Descartar"]].forEach(([e,t])=>{const b=document.createElement("button");b.textContent=t;b.onclick=()=>revisar(a.id,e);d.appendChild(b);});
  fila(tb,[a.id,a.transaccion_id,a.score_original,a.estado_revision,a.revisado_por,d]);});
}
async function metricas(){
 const r=await fetch("/demo/metricas");$("met").textContent=r.ok?JSON.stringify(await r.json(),null,2):"HTTP "+r.status;
}
async function salud(){
 try{const r=await fetch("/health");const j=await r.json();$("salud").textContent=j.status+" | BD: "+j.database+" | modelo cargado: "+j.modelo_cargado+" ("+j.modelo_version+")";}
 catch(e){$("salud").textContent="sin respuesta";}
}
preset("normal");salud();
</script></body></html>"""


@router.get("/demo", response_class=HTMLResponse, include_in_schema=False)
def pagina_demo() -> HTMLResponse:
    return HTMLResponse(PAGINA)


@router.get("/demo/metricas")
def metricas_demo(request: Request) -> dict:
    """Matriz de confusión del modelo cargado sobre data/test.csv (sintético)."""
    from app.main import FEATURE_COLUMNS, get_model_service, get_umbral_fraude  # noqa: PLC0415

    if not TEST_CSV.exists():
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No existe data/test.csv.")
    servicio = get_model_service(request)
    if not servicio.esta_cargado:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Modelo no disponible.")
    df = pd.read_csv(TEST_CSV)
    proba = servicio._modelo.predict_proba(df[FEATURE_COLUMNS].to_numpy(dtype=float))[:, 1]
    umbral = get_umbral_fraude()
    pred = proba >= umbral
    real = df["es_fraude"].to_numpy(dtype=int) == 1
    vp = int((pred & real).sum())
    fn = int((~pred & real).sum())
    fp = int((pred & ~real).sum())
    vn = int((~pred & ~real).sum())
    return {
        "datos": "sintéticos (data/test.csv)",
        "umbral": umbral,
        "muestras": int(len(df)),
        "vp": vp,
        "fn": fn,
        "fp": fp,
        "vn": vn,
        "pct_fraudes_detectados": round(vp / (vp + fn) * 100, 2) if vp + fn else None,
        "pct_legitimos_bloqueados": round(fp / (fp + vn) * 100, 2) if fp + vn else None,
    }
