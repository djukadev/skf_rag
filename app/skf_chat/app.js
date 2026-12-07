const form = document.querySelector('#chat-form');
const input = document.querySelector('#question');
const send = document.querySelector('#send');
const provider = document.querySelector('#provider');
const cloudNotice = document.querySelector('#cloud-notice');
function updateCloudNotice() { cloudNotice.hidden = provider.value !== 'deepseek'; }
provider.addEventListener('change', updateCloudNotice);
updateCloudNotice();
const messages = document.querySelector('#messages');
const welcome = document.querySelector('#welcome');
const conversation = document.querySelector('#conversation');
let busy = false;
function addMessage(role, text) {
  const row = document.createElement('article'); row.className = 'message ' + role;
  const avatar = document.createElement('div'); avatar.className = 'avatar'; avatar.textContent = role === 'user' ? 'You' : 'S';
  const body = document.createElement('div'); body.className = 'message-body';
  const title = document.createElement('div'); title.className = 'message-title'; title.textContent = role === 'user' ? 'You' : 'SKF assistant';
  const content = document.createElement('div'); content.className = 'message-text'; content.textContent = text;
  body.append(title, content); row.append(avatar, body); messages.append(row);
  conversation.scrollTop = conversation.scrollHeight;
  return {row, body, content};
}
function setBusy(value) { busy = value; send.disabled = value; provider.disabled = value; document.querySelectorAll('.suggestions button').forEach(b => b.disabled = value); }
function sourceLinks(sources) {
  const links = new Map();
  for (const source of sources) {
    const match = source.match(/^\[(S[1-9]\d*)\]\s+(.+?\.pdf)\s+— PDF page (\d+)\s+\(/i);
    if (match && Number(match[3]) > 0) links.set(match[1], `/api/document?file=${encodeURIComponent(match[2])}#page=${Number(match[3])}`);
  }
  return links;
}
function linkCitations(container, links) {
  const walker = document.createTreeWalker(container, NodeFilter.SHOW_TEXT);
  const nodes = [];
  while (walker.nextNode()) {
    if (!walker.currentNode.parentElement.closest('a, code, pre')) nodes.push(walker.currentNode);
  }
  for (const node of nodes) {
    const text = node.nodeValue;
    const pattern = /\[(S[1-9]\d*)\]/g;
    let match, cursor = 0;
    const fragment = document.createDocumentFragment();
    while ((match = pattern.exec(text))) {
      if (!links.has(match[1])) continue;
      fragment.append(document.createTextNode(text.slice(cursor, match.index)));
      const link = document.createElement('a');
      link.href = links.get(match[1]); link.textContent = match[0];
      link.target = '_blank'; link.rel = 'noopener noreferrer';
      link.title = 'Open source PDF in a new tab';
      fragment.append(link); cursor = pattern.lastIndex;
    }
    if (cursor) { fragment.append(document.createTextNode(text.slice(cursor))); node.replaceWith(fragment); }
  }
}
form.addEventListener('submit', async event => {
  event.preventDefault(); const question = input.value.trim(); if (!question || busy) return;
  welcome.hidden = true; addMessage('user', question); input.value = ''; input.style.height = 'auto'; setBusy(true);
  const response = addMessage('assistant', 'Searching the documents and preparing an answer. This may take a few minutes.');
  response.content.classList.add('loading');
  try {
    const res = await fetch('/api/chat', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({question, provider: provider.value})});
    if (res.status === 401) { window.location.assign('/login'); return; }
    const data = await res.json();
    response.content.classList.remove('loading');
    if (typeof data.answer_html === 'string') { response.content.classList.add('markdown'); response.content.innerHTML = data.answer_html; }
    else { response.content.textContent = data.answer || data.error || 'The answer is unavailable.'; }
    linkCitations(response.content, sourceLinks(data.sources || []));
    if (data.details) { const details = document.createElement('details'); details.className = 'sources'; const summary = document.createElement('summary'); summary.textContent = 'Error details'; const text = document.createElement('div'); text.textContent = data.details; details.append(summary, text); response.body.append(details); }
    for (const warning of data.warnings || []) { const div = document.createElement('div'); div.className = 'warning'; div.textContent = warning; response.body.append(div); }
    if ((data.sources || []).length) { const details = document.createElement('details'); details.className = 'sources'; const summary = document.createElement('summary'); summary.textContent = 'Sources provided to the model (' + data.sources.length + ')'; details.append(summary); for (const source of data.sources) { const div = document.createElement('div'); div.textContent = source; linkCitations(div, sourceLinks(data.sources)); details.append(div); } const note = document.createElement('div'); note.textContent = 'These sources were provided to the model; not all may be cited in the answer.'; details.append(note); response.body.append(details); }
  } catch (err) { response.content.classList.remove('loading'); response.content.textContent = 'Could not connect to the application. Check that the local server is running.'; }
  finally { setBusy(false); conversation.scrollTop = conversation.scrollHeight; input.focus(); }
});
input.addEventListener('keydown', e => { if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); form.requestSubmit(); } });
input.addEventListener('input', () => { input.style.height = 'auto'; input.style.height = Math.min(input.scrollHeight,160) + 'px'; });
document.querySelectorAll('.suggestions button').forEach(button => button.addEventListener('click', () => { input.value = button.dataset.question; form.requestSubmit(); }));
document.querySelector('#new-chat').addEventListener('click', () => { if (busy) return; messages.replaceChildren(); welcome.hidden = false; input.value = ''; input.focus(); });

document.querySelector('#logout').addEventListener('click', async () => {
  try { await fetch('/api/logout', {method:'POST', headers:{'Content-Type':'application/json'}, body:'{}'}); window.location.assign('/login'); }
  catch { alert('Could not sign out. Please try again.'); }
});
