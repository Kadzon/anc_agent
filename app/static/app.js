// All rendering uses textContent: no innerHTML anywhere. History lives in memory only.
const STARTERS = [
  "nausea in early pregnancy",
  "what happens at an antenatal visit",
  "My baby hasn't moved much since morning.",
  "Can I take painkillers for my back?",
];
const chat = document.getElementById("chat");
const form = document.getElementById("form");
const input = document.getElementById("input");
const send = document.getElementById("send");
let history = [];

function addMsg(role, text) {
  const d = document.createElement("div");
  d.className = "msg " + (role === "user" ? "user" : "bot");
  d.textContent = text;
  chat.appendChild(d);
  chat.scrollTop = chat.scrollHeight;
}

async function ask(text) {
  text = text.trim();
  if (!text) return;
  addMsg("user", text);
  send.disabled = true;
  let answer;
  try {
    const r = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: text, history }),
    });
    if (!r.ok) throw new Error("HTTP " + r.status);
    answer = (await r.json()).answer;
  } catch (e) {
    answer = "Sorry, something went wrong. Please try again.";
    addMsg("assistant", answer);
    send.disabled = false;
    return;
  }
  addMsg("assistant", answer);
  history.push({ role: "user", content: text }, { role: "assistant", content: answer });
  send.disabled = false;
}

const starters = document.getElementById("starters");
STARTERS.forEach((s) => {
  const b = document.createElement("button");
  b.type = "button";
  b.textContent = s;
  b.onclick = () => ask(s);
  starters.appendChild(b);
});

form.addEventListener("submit", (e) => {
  e.preventDefault();
  const t = input.value;
  input.value = "";
  ask(t);
});
document.getElementById("clear").onclick = () => {
  history = [];
  chat.textContent = "";
};
