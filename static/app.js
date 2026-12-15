const form = document.getElementById("form");
const result = document.getElementById("result");

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  const data = Object.fromEntries(new FormData(form));
  for (const el of form.querySelectorAll("input[type=number]")) data[el.name] = Number(el.value);

  const res = await fetch("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(data),
  });
  const body = await res.json();
  if (!res.ok) return alert(body.error);

  result.hidden = false;
  result.className = body.risk_band;
  document.getElementById("bar").style.width = `${Math.round(body.risk_probability * 100)}%`;
  document.getElementById("band").textContent = body.risk_band.toUpperCase();
  document.getElementById("prob").textContent = `${(body.risk_probability * 100).toFixed(1)}% probability`;
});
