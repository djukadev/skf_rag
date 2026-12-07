const form = document.querySelector('#login-form');
const error = document.querySelector('#error');
form.addEventListener('submit', async event => {
  event.preventDefault();
  const button = form.querySelector('button');
  button.disabled = true; error.hidden = true;
  try {
    const response = await fetch('/api/login', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({username:form.username.value, password:form.password.value})});
    if (response.ok) { window.location.assign('/'); return; }
    const data = await response.json(); error.textContent = data.error || 'Unable to sign in.';
  } catch { error.textContent = 'Could not connect to the application.'; }
  error.hidden = false; button.disabled = false;
});
