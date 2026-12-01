// DOM interaction tests, no browser or external account is used.
import {JSDOM} from 'jsdom';
import {readFile} from 'node:fs/promises';
import {existsSync} from 'node:fs';
import {execFileSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';
import assert from 'node:assert/strict';

const localPython = fileURLToPath(new URL(process.platform === 'win32' ? '../.venv/Scripts/python.exe' : '../.venv/bin/python', import.meta.url));
const python = process.env.PYTHON || (existsSync(localPython) ? localPython : 'python');
const renderer = fileURLToPath(new URL('./render_account_fixtures.py', import.meta.url));
const fixtures = JSON.parse(execFileSync(python, ['-B', renderer], {encoding: 'utf8'}));
const source=await readFile(new URL('../ui/frontend/approved.js',import.meta.url),'utf8');
const portalSource=await readFile(new URL('../ui/frontend/portal.js',import.meta.url),'utf8');
const approved=(await import('data:text/javascript;base64,'+Buffer.from(source).toString('base64'))).default;
const portal=(await import('data:text/javascript;base64,'+Buffer.from(portalSource).toString('base64'))).default;
let passed=0;
function setup(markup,widget=approved,messages=[],data={}) {
  const dom=new JSDOM('<div id="host"><div class="portal-mount"></div></div>',{url:'http://localhost/',pretendToBeVisual:true});
  const win=dom.window;
  win.HTMLDialogElement.prototype.showModal=function(){this.open=true;};
  win.HTMLDialogElement.prototype.close=function(){this.open=false;};
  win.HTMLElement.prototype.scrollTo=function(){};
  win.confirm=()=>true;
  globalThis.document=win.document;globalThis.window=win;globalThis.sessionStorage=win.sessionStorage;
  globalThis.NodeFilter=win.NodeFilter;
  globalThis.CSS={escape:s=>String(s).replace(/[^a-zA-Z0-9_-]/g,'_')};
  const calls=[];
  const cleanup=widget({parentElement:win.document.querySelector('#host'),data:{markup,messages,conversation_id:'test',...data},setTriggerValue:(name,value)=>calls.push(value)});
  return {win,doc:win.document,calls,dispose:cleanup,cleanup:()=>{cleanup();dom.window.close();}};
}
function test(name,fn){fn();passed++;console.log('PASS '+name);}
function submit(ctx,form){form.dispatchEvent(new ctx.win.Event('submit',{bubbles:true,cancelable:true}));}

test('registration opens privacy and terms without sending or clearing the form',()=>{
  const ctx=setup(fixtures.home,approved,[],{support_email:'privacy+requests@example.test'});
  try {
    ctx.doc.querySelector('[data-auth-open=register]').click();
    const auth=ctx.doc.querySelector('.auth-dialog');
    const info=ctx.doc.querySelector('.info-dialog');
    const email=auth.querySelector('[name=username]');
    email.value='new@example.test';
    auth.querySelector('[data-dialog=policy]').click();
    assert.equal(info.open,true);
    assert.match(info.textContent,/mã tài khoản/);
    assert.equal(info.querySelector('a').getAttribute('href'),'mailto:privacy%2Brequests@example.test');
    info.querySelector('.dialog-close').click();
    auth.querySelector('[data-dialog=terms]').click();
    assert.match(info.querySelector('h2').textContent,/Điều khoản sử dụng/);
    info.querySelector('.dialog-close').click();
    assert.equal(auth.open,true);
    assert.equal(email.value,'new@example.test');
    assert.equal(ctx.calls.length,0);
  } finally {ctx.cleanup();}
});

test('reattaching opens the file picker and preserves an existing draft',()=>{
  const ctx=setup(fixtures.home,approved,[{id:'q',role:'user',content:'Kiểm tra hợp đồng'},{id:'a',role:'assistant',content:'Căn cứ'}]);
  try {
    const pane=ctx.doc.querySelector('[data-pane="chat"]');
    const button=ctx.doc.createElement('button');
    button.dataset.reattach='a';
    pane.append(button);
    const input=pane.querySelector('textarea');
    let filePicks=0;
    pane.querySelector('.vl-file-input').click=()=>filePicks++;
    button.click();
    assert.equal(input.value,'Kiểm tra hợp đồng');
    input.value='Một câu hỏi đang soạn';
    button.click();
    assert.equal(input.value,'Một câu hỏi đang soạn');
    assert.equal(filePicks,2);
    assert.equal(ctx.calls.length,0);
  } finally { ctx.cleanup(); }
});

test('AI appears first; login opens only on click',()=>{
  const ctx=setup(fixtures.home);assert.equal(ctx.doc.querySelector('.auth-dialog').open,false);
  ctx.doc.querySelector('[data-auth-open=login]').click();assert.equal(ctx.doc.querySelector('.auth-dialog').open,true);ctx.cleanup();
});
test('forgot-password requires email but no hidden password',()=>{
  const ctx=setup(fixtures.home);ctx.doc.querySelector('[data-auth-open=login]').click();ctx.doc.querySelector('[data-auth-mode=forgot]').click();
  const form=ctx.doc.querySelector('.auth-form');assert.equal(form.elements.password.disabled,true);form.elements.username.value='user@example.com';
  submit(ctx,form);assert.equal(ctx.calls[0].mode,'forgot');assert.equal(ctx.calls[0].username,'user@example.com');ctx.cleanup();
});
test('registration rejects mismatching passwords without sending credentials',()=>{
  const ctx=setup(fixtures.home);ctx.doc.querySelector('[data-auth-open=register]').click();const form=ctx.doc.querySelector('.auth-form');
  form.elements.username.value='user@example.com';form.elements.full_name.value='Test User';form.elements.password.value='password-one';form.elements.confirm_password.value='password-two';submit(ctx,form);
  assert.equal(ctx.calls.length,0);assert.equal(ctx.doc.querySelector('.auth-error').hidden,false);ctx.cleanup();
});
test('registration sends email/name and clears password fields',()=>{
  const ctx=setup(fixtures.home);ctx.doc.querySelector('[data-auth-open=register]').click();const form=ctx.doc.querySelector('.auth-form');
  form.elements.username.value='user@example.com';form.elements.full_name.value='Test User';form.elements.password.value='password-one';form.elements.confirm_password.value='password-one';submit(ctx,form);
  assert.equal(ctx.calls[0].mode,'register');assert.equal(ctx.calls[0].full_name,'Test User');assert.equal(form.elements.password.value,'');ctx.cleanup();
});
test('answer report consent starts unchecked and sends no chat text',()=>{
  const ctx=setup(fixtures.chat,approved,[{id:'q1',role:'user',content:'Private question'},{id:'a1',role:'assistant',content:'Private answer'}]);
  ctx.doc.querySelector('[data-feedback=down]').click();const form=ctx.doc.querySelector('.feedback-form');assert.equal(form.elements.share_consent.checked,false);submit(ctx,form);
  assert.equal(ctx.calls[0].share_consent,false);assert.equal(ctx.calls[0].id,'a1');assert.equal(ctx.calls[0].question,undefined);ctx.cleanup();
});
test('answer report only sends consent flag when explicitly checked',()=>{
  const ctx=setup(fixtures.chat,approved,[{id:'q1',role:'user',content:'Private question'},{id:'a1',role:'assistant',content:'Private answer'}]);
  ctx.doc.querySelector('[data-feedback=down]').click();const form=ctx.doc.querySelector('.feedback-form');form.elements.share_consent.checked=true;submit(ctx,form);assert.equal(ctx.calls[0].share_consent,true);ctx.cleanup();
});
test('password change submits current/new password without persisting fields',()=>{
  const ctx=setup(fixtures['account-password'],portal);const form=ctx.doc.querySelector('form');
  form.elements.current_password.value='old-test-password';form.elements.password.value='new-test-password';form.elements.confirm_password.value='new-test-password';submit(ctx,form);
  assert.equal(ctx.calls[0].type,'account_change_password');assert.equal(ctx.calls[0].fields.current_password,'old-test-password');assert.equal(form.elements.password.value,'');ctx.cleanup();
});
test('admin user search hides unmatched rows',()=>{
  const ctx=setup(fixtures['admin-users'],portal);const input=ctx.doc.querySelector('[data-search]');input.value='no such account';input.dispatchEvent(new ctx.win.Event('input',{bubbles:true}));assert.equal(ctx.doc.querySelector('tr[data-search-row]').hidden,true);ctx.cleanup();
});
test('a stale admin timeout cannot cover a newly rendered page',()=>{
  const dom=new JSDOM('<div id="host"><div class="portal-mount"></div></div>',{url:'http://localhost/',pretendToBeVisual:true});
  const win=dom.window;globalThis.document=win.document;globalThis.window=win;globalThis.Element=win.Element;globalThis.CSS={escape:s=>String(s).replace(/[^a-zA-Z0-9_-]/g,'_')};
  const parentElement=win.document.querySelector('#host');
  const originalSetTimeout=globalThis.setTimeout, originalClearTimeout=globalThis.clearTimeout;
  const timers=new Map();let nextTimer=0;let staleCallback;
  globalThis.setTimeout=(callback,delay,...args)=>{const id=++nextTimer;timers.set(id,{callback,delay,args});if(delay===45000)staleCallback=()=>callback(...args);return id;};
  globalThis.clearTimeout=id=>timers.delete(id);
  try {
    const render=data=>portal({parentElement,data:{markup:data},setTriggerValue:()=>{}});
    render(fixtures['admin-users']);
    win.document.querySelector('.admin-nav[data-route]').click();
    assert.equal(win.document.querySelector('.portal-mount').getAttribute('aria-busy'),'true');
    render(fixtures['admin-documents']);
    assert.ok(win.document.querySelector('.admin-nav.active[data-route="admin-documents"]'));
    staleCallback(); // Simulate a timeout already queued when Streamlit replaces the view.
    assert.equal(win.document.querySelector('.portal-mount').getAttribute('aria-busy'),'false');
    assert.equal(win.document.querySelector('.portal-client-error'),null);
    const progress=win.document.querySelector('.portal-progress');if(progress)assert.equal(progress.hidden,true);
  } finally {
    globalThis.setTimeout=originalSetTimeout;globalThis.clearTimeout=originalClearTimeout;
    dom.window.close();
  }
});
test('late navigation renders cannot replace the latest selected view',()=>{
  const ctx=setup(fixtures.home);
  const parentElement=ctx.doc.querySelector('#host');
  let dispose=ctx.dispose;
  // Keep one mount, just as Streamlit does while replacing component data.
  const rerender=(view,ack)=>{
    dispose();
    const template=ctx.doc.createElement('template');
    template.innerHTML=fixtures.home;
    template.content.querySelector('.vl-app').dataset.view=view;
    template.content.querySelectorAll('.nav-item').forEach(button=>{
      const active=button.dataset.view===view;
      button.classList.toggle('active',active);
      if(active)button.setAttribute('aria-current','page');else button.removeAttribute('aria-current');
    });
    const markup=template.innerHTML;
    dispose=approved({parentElement,data:{markup,messages:[],conversation_id:'test',navigation_ack:ack},
      setTriggerValue:(_name,value)=>ctx.calls.push(value)});
  };
  ctx.doc.querySelector('.nav-item[data-view="documents"]').click();
  const first=ctx.calls.at(-1);
  ctx.doc.querySelector('.nav-item[data-view="faq"]').click();
  const latest=ctx.calls.at(-1);
  rerender('documents',first.action_id);
  assert.equal(ctx.doc.querySelector('.vl-app').dataset.view,'faq');
  assert.equal(ctx.doc.querySelector('.nav-item.active').dataset.view,'faq');
  assert.equal(ctx.calls.at(-1).action_id,latest.action_id);
  const callCount=ctx.calls.length;
  rerender('documents',first.action_id);
  assert.equal(ctx.calls.length,callCount,'Do not resend for the same stale acknowledgement');
  rerender('faq',latest.action_id);
  assert.equal(ctx.doc.querySelector('.vl-mount').dataset.pendingNavigationId,undefined);
  ctx.doc.querySelector('.nav-item[data-view="topics"]').click();
  ctx.doc.querySelector('[data-event="new_chat"]').click();
  assert.equal(ctx.doc.querySelector('.vl-mount').dataset.pendingNavigationId,undefined);
  rerender('chat',latest.action_id);
  assert.equal(ctx.doc.querySelector('.vl-app').dataset.view,'chat');
  dispose();ctx.cleanup();
});
test('long completed answers are visible immediately without a typing delay',()=>{
  const parsed=new JSDOM(fixtures.chat);
  const article=parsed.window.document.querySelector('.assistant-message');
  const fullText='Nguyên văn điều khoản và các điều kiện áp dụng. '.repeat(500);
  article.setAttribute('data-typing','true');article.classList.add('is-typing');
  article.querySelector('.answer-markdown').textContent=fullText;
  const ctx=setup(parsed.window.document.body.innerHTML);
  assert.equal(ctx.doc.querySelector('.answer-markdown').textContent,fullText);
  assert.equal(ctx.doc.querySelector('.assistant-message').classList.contains('is-typing'),false);
  assert.equal(ctx.doc.querySelector('[data-typing]'),null);
  ctx.cleanup();parsed.window.close();
});
test('profile history stays open on a chat redraw and closes on selection or account change',()=>{
  const ctx=setup(fixtures.chat,approved,[],{conversation_id:'owner-a:c1',open_history:true});
  let dispose=ctx.dispose;
  const dialog=()=>ctx.doc.querySelector('.info-dialog');
  const redraw=(conversation_id,open_history=false)=>{
    dispose();
    dispose=approved({parentElement:ctx.doc.querySelector('#host'),
      data:{markup:fixtures.chat,messages:[],conversation_id,open_history},
      setTriggerValue:(_name,value)=>ctx.calls.push(value)});
  };
  try {
    assert.equal(dialog().open,true);
    redraw('owner-a:c1');
    dialog().querySelector('button[data-conversation="c1"]').click();
    assert.equal(ctx.calls.at(-1).type,'switch');
    assert.equal(ctx.calls.at(-1).id,'c1');
    assert.equal(dialog().open,false);
    redraw('owner-a:c1',true);
    redraw('owner-b:c1');
    assert.equal(dialog().open,false);
    assert.equal(dialog().querySelector('.dialog-body').textContent,'');
  } finally {dispose();ctx.win.close();}
});
function withAttachmentReaders(fn) {
  const original = globalThis.FileReader;
  const readers = [];
  globalThis.FileReader = class {
    constructor() { this.readyState=0; readers.push(this); }
    readAsDataURL(file) { this.file=file; this.readyState=1; }
    abort() { this.readyState=2; this.aborted=true; this.onabort?.(); }
    finish() { this.readyState=2; this.result='data:text/plain;base64,Y29udHJhY3Q='; this.onload?.(); }
  };
  const ctx = setup(fixtures.home);
  const form = ctx.doc.querySelector('.composer');
  const fileInput = form.querySelector('.vl-file-input');
  const choose = (name, size=8) => {
    Object.defineProperty(fileInput, 'files', {configurable:true, value:[{name,size,type:'text/plain'}]});
    fileInput.dispatchEvent(new ctx.win.Event('change',{bubbles:true}));
    return readers.at(-1);
  };
  try { fn(ctx, form, choose, readers); }
  finally { ctx.cleanup(); globalThis.FileReader=original; }
}
test('attachment submission waits for the file read to finish',()=>withAttachmentReaders((ctx,form,choose)=>{
  const reader=choose('contract.txt');
  form.querySelector('textarea').value='Review this document';
  submit(ctx,form);
  assert.equal(ctx.calls.length,0);
  assert.equal(form.querySelector('textarea').value,'Review this document');
  assert.match(form.querySelector('.preview-size').textContent,/Đang đọc/);
  reader.finish();submit(ctx,form);
  assert.equal(ctx.calls[0].attachment.name,'contract.txt');
}));
test('late reads cannot replace the most recently selected attachment',()=>withAttachmentReaders((ctx,form,choose)=>{
  const first=choose('old.txt'), second=choose('new.txt');
  assert.equal(first.aborted,true);
  second.finish();first.finish();
  assert.equal(form.querySelector('.preview-name').textContent,'new.txt');
  submit(ctx,form);assert.equal(ctx.calls[0].attachment.name,'new.txt');
}));
test('removing a pending attachment prevents a late callback from restoring it',()=>withAttachmentReaders((ctx,form,choose)=>{
  const reader=choose('removed.txt');
  form.querySelector('.preview-remove').click();reader.finish();
  assert.equal(reader.aborted,true);
  assert.equal(form.querySelector('.composer-attachment-bar').style.display,'none');
  submit(ctx,form);assert.equal(ctx.calls.length,0);
}));
test('a disposed component ignores attachment callbacks',()=>withAttachmentReaders((ctx,form,choose)=>{
  const reader=choose('old-render.txt');
  ctx.dispose();reader.finish();
  assert.equal(reader.aborted,true);
  assert.equal(ctx.calls.length,0);
  assert.notEqual(form.querySelector('.preview-size').textContent,'8 B');
}));
test('invalid replacement cannot silently submit the previous attachment',()=>withAttachmentReaders((ctx,form,choose)=>{
  choose('old.txt').finish();choose('program.exe');
  submit(ctx,form);assert.equal(ctx.calls.length,0);
  assert.equal(form.querySelector('.composer-attachment-bar').style.display,'none');
}));
test('file read errors allow retry without a stuck composer',()=>withAttachmentReaders((ctx,form,choose)=>{
  const reader=choose('broken.txt');reader.onerror();
  assert.equal(form.querySelector('.composer-attachment-bar').style.display,'none');
  choose('retry.txt').finish();submit(ctx,form);
  assert.equal(ctx.calls[0].attachment.name,'retry.txt');
}));
console.log(`${passed} frontend interaction checks passed.`);
