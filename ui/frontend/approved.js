export default function(component) {
  try {
    const {parentElement, data, setTriggerValue} = component || {};
    if (!parentElement || !data || typeof data.markup !== 'string') {
      return () => {};
    }
    const browser = typeof data.browser_view === 'string' ? browserSession(data.browser_view) : null;
    const esc = value => String(value ?? '')
      .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;').replace(/'/g, '&#39;');
    let mount = parentElement.querySelector('.vl-mount');
    if (!mount) {
      mount = document.createElement('div');
      mount.className = 'vl-mount';
      parentElement.appendChild(mount);
    }
    const oldApp = mount.querySelector('.vl-app');
    const oldView = oldApp?.dataset?.view || '';
    const oldConversation = mount.dataset ? (mount.dataset.conversation || '') : '';
    const nextConversation = data.conversation_id || '';
    const sameConversation = Boolean(oldApp) && oldConversation === nextConversation;
    const historyWasOpen = sameConversation && oldApp.querySelector('.info-dialog[open][data-history]');
    const previousDrafts = {};
    mount.querySelectorAll('.composer textarea').forEach((ta, idx) => {
      const key = ta.id || `composer_${idx}`;
      if (ta.value) previousDrafts[key] = ta.value;
    });
    const oldActiveTextarea = oldView
      ? mount.querySelector(`.view-pane[data-pane="${CSS.escape(oldView)}"] .composer textarea`)
      : null;
    const oldInput = oldActiveTextarea || mount.querySelector('#vl-question') || mount.querySelector('.composer textarea');
    const previousDraft = oldInput ? oldInput.value : (Object.values(previousDrafts)[0] || '');
    const getDetailsKey = (el, idx) => {
      const msgId = el.closest('[data-msg-id]')?.dataset?.msgId || '';
      const pane = el.closest('.view-pane')?.dataset?.pane || '';
      const cls = el.className || '';
      const summary = (el.querySelector('summary')?.textContent || '').trim().slice(0, 160);
      return `${pane}|${msgId}|${cls}|${summary || idx}`;
    };
    const detailsState = new Map();
    if (oldApp) {
      oldApp.querySelectorAll('details').forEach((el, idx) => {
        if (el.closest('.message-feed') && !sameConversation) return;
        detailsState.set(getDetailsKey(el, idx), Boolean(el.open));
      });
    }
    const oldMsgCount = oldApp ? oldApp.querySelectorAll('.user-message, .assistant-message').length : 0;
    const oldBusy = Boolean(oldApp && oldApp.dataset?.busy === 'true');
    const oldFeedEl = oldApp?.querySelector('.message-feed');
    const oldFeedScroll = oldFeedEl ? (() => {
      const scrollTop = oldFeedEl.scrollTop || 0;
      const scrollHeight = oldFeedEl.scrollHeight || 0;
      const clientHeight = oldFeedEl.clientHeight || 0;
      const atBottom = scrollHeight > 0
        ? (scrollHeight - scrollTop - clientHeight) <= 48
        : scrollTop === 0;
      return {scrollTop, scrollHeight, clientHeight, atBottom};
    })() : null;
    const savedScrolls = new Map();
    if (oldApp) {
      ['.left-navigation', '.sidebar-conv-list', '.right-panel', '.center-panel'].forEach(sel => {
        const el = oldApp.querySelector(sel);
        if (el && el.scrollTop) savedScrolls.set(sel, el.scrollTop);
      });
      oldApp.querySelectorAll('.view-pane[data-pane]').forEach(pane => {
        if (pane.scrollTop) savedScrolls.set(`.view-pane[data-pane="${pane.dataset.pane}"]`, pane.scrollTop);
      });
    }
    const oldAuthDialog = mount.querySelector('.auth-dialog');
    const oldAuthOpen = Boolean(oldAuthDialog?.open);
    const oldAuthMode = oldAuthDialog?.dataset.mode || 'login';
    const oldAuthUsername = oldAuthDialog?.querySelector('[name="username"]')?.value || '';
    const oldAuthPending = Boolean(oldAuthDialog?.querySelector('.auth-submit')?.disabled);
    // Markup is constructed and escaped by the server. User text is never
    // concatenated into DOM markup here.
    mount.innerHTML = data.markup;
    mount.dataset.conversation = nextConversation;
    const app = mount.querySelector('.vl-app');
    if (!app) {
      return () => {};
    }
    if (detailsState.size > 0) {
      app.querySelectorAll('details').forEach((el, idx) => {
        if (el.closest('.message-feed') && !sameConversation) return;
        const key = getDetailsKey(el, idx);
        if (detailsState.has(key)) {
          el.open = detailsState.get(key);
        }
      });
    }
    savedScrolls.forEach((top, sel) => {
      const el = app.querySelector(sel);
      if (el) el.scrollTop = top;
    });
    const showView = view => {
      app.dataset.view = view;
      app.querySelectorAll('.nav-item').forEach(button => {
        const active = button.dataset.view === view;
        button.classList.toggle('active', active);
        if (active) button.setAttribute('aria-current', 'page');
        else button.removeAttribute('aria-current');
      });
    };
    const clearPendingNavigation = () => {
      delete mount.dataset.pendingNavigationId;
      delete mount.dataset.pendingNavigationView;
      delete mount.dataset.navigationRetriedFor;
    };
    if (mount.dataset.pendingNavigationId) {
      if (data.navigation_ack === mount.dataset.pendingNavigationId
          || oldConversation !== (data.conversation_id || '')) {
        clearPendingNavigation();
      } else {
        // A server render may still belong to an earlier click. Keep the
        // latest choice until its exact action is acknowledged, even if a
        // response arrives while another query is consuming server time.
        showView(mount.dataset.pendingNavigationView);
        const staleAck = data.navigation_ack || 'initial';
        if (mount.dataset.navigationRetriedFor !== staleAck) {
          mount.dataset.navigationRetriedFor = staleAck;
          setTriggerValue('action', {type:'navigate', view:mount.dataset.pendingNavigationView,
            action_id:mount.dataset.pendingNavigationId});
        }
      }
    }
    const input = app.querySelector('#vl-question');
    const busy = app.dataset ? (app.dataset.busy === 'true') : false;
    let sent = false;
    let toastTimer;
    let actionSeq = 0;
    const emit = action => {
      if (!action || typeof action !== 'object') return;
      if (browser && action.type === 'logout') {
        browser.submit('logout').catch(() => toast('Chưa thể đăng xuất. Vui lòng thử lại.'));
        return;
      }
      if (action.type === 'query') {
        if (sent || busy) return;
        sent = true;
        setTimeout(() => { sent = false; }, 2500);
      }
      action.action_id = String(Date.now()) + '_' + (++actionSeq) + '_' + Math.random().toString(36).slice(2, 7);
      if (action.type === 'navigate') {
        mount.dataset.pendingNavigationId = action.action_id;
        mount.dataset.pendingNavigationView = action.view;
        delete mount.dataset.navigationRetriedFor;
      } else if (['query','new_chat','switch','portal_route','logout'].includes(action.type)) {
        clearPendingNavigation();
      }
      setTriggerValue('action', action);
    };
    const toast = text => {
      const node = app.querySelector('.toast');
      if (!node) return;
      node.textContent = text;
      node.classList.add('visible');
      clearTimeout(toastTimer);
      toastTimer = setTimeout(() => node.classList.remove('visible'), 3200);
    };
    const authDialog = app.querySelector('.auth-dialog');
    const authForm = authDialog?.querySelector('.auth-form');
    let authPending = false;
    const setAuthMode = mode => {
      if (!authDialog) return;
      if(!['login','register','forgot','reset-sent','verify-sent'].includes(mode)) mode='login';
      const register = mode === 'register';
      const sentMode = mode === 'reset-sent' || mode === 'verify-sent';
      authPending = false;
      authDialog.dataset.mode = mode;
      const titles={login:'Chào mừng trở lại',register:'Tạo tài khoản của bạn',forgot:'Quên mật khẩu?','reset-sent':'Kiểm tra hộp thư của bạn','verify-sent':'Kiểm tra hộp thư của bạn'};
      const descriptions={login:'Đăng nhập để lưu và tiếp tục cuộc trò chuyện.',register:'Lưu lịch sử riêng và tra cứu thuận tiện hơn.',forgot:'Nhập email đã đăng ký để nhận liên kết đặt lại.','reset-sent':'Mở email và chọn liên kết khôi phục mật khẩu.','verify-sent':'Mở email và nhấn liên kết xác minh để kích hoạt tài khoản.'};
      authDialog.querySelector('#auth-title').textContent=titles[mode];
      authDialog.querySelector('.auth-description').textContent=descriptions[mode];
      authForm.querySelector('.auth-submit span').textContent={login:'Đăng nhập',register:'Tạo tài khoản',forgot:'Gửi liên kết khôi phục','reset-sent':'Đã gửi yêu cầu','verify-sent':'Đã gửi email'}[mode];
      authForm.querySelector('.auth-submit').disabled=false;
      const password = authDialog.querySelector('[name="password"]');
      const confirm = authDialog.querySelector('[name="confirm_password"]');
      password.autocomplete = register ? 'new-password' : 'current-password';
      password.minLength = register ? 8 : 1;
      password.required = ['login','register'].includes(mode);
      password.disabled = !password.required;
      authForm.elements.full_name.required=register;
      authForm.elements.full_name.disabled=!register;
      authForm.elements.username.required=!sentMode;
      authForm.elements.username.disabled=sentMode;
      confirm.required = register;
      confirm.disabled = !register;
      const sentMessage = authDialog.querySelector('.auth-sent-only > p');
      if (sentMessage) sentMessage.textContent = mode === 'verify-sent'
        ? `Nếu yêu cầu đăng ký được tiếp nhận, email xác minh đã được gửi tới ${authForm.elements.username.value.trim()}. Hãy kiểm tra Hộp thư đến và Thư rác, rồi quay lại đây để đăng nhập.`
        : 'Nếu email khớp với tài khoản, liên kết khôi phục sẽ được gửi tới hộp thư. Hãy kiểm tra cả thư mục spam.';
      const sentSwitch = authDialog.querySelector('.auth-switch.auth-sent-only button');
      if (sentSwitch) {
        sentSwitch.textContent = mode === 'verify-sent' ? 'Quay lại đăng nhập' : 'Nhập email khác';
        sentSwitch.dataset.authMode = mode === 'verify-sent' ? 'login' : 'forgot';
      }
      authDialog.querySelector('.auth-error').hidden = true;
    };
    const showAuthError = message => {
      const error = authDialog?.querySelector('.auth-error');
      if (error) { error.textContent = message; error.hidden = false; }
    };
    const openAuth = mode => {
      if (!authDialog) return;
      if (busy) { toast('Bạn có thể đăng nhập sau khi trợ lý trả lời xong.'); return; }
      setAuthMode(mode);
      if (!authDialog.open) authDialog.showModal();
      authDialog.querySelector('[name="username"]').focus();
    };
    const closeAuth = () => { if (authDialog?.open && !authPending) authDialog.close(); };
    const onAuthSubmit = async event => {
      event.preventDefault();
      if (authPending || busy) return;
      const username = authForm.elements.username.value.trim();
      const password = authForm.elements.password.value;
      const confirm = authForm.elements.confirm_password.value;
      const mode = authDialog.dataset.mode;
      if (mode === 'register' && password !== confirm) {
        showAuthError('Hai mật khẩu chưa khớp. Vui lòng kiểm tra lại.');
        return;
      }
      if (!authForm.reportValidity()) return;
      authPending = true;
      authForm.querySelector('.auth-submit').disabled = true;
      authForm.querySelectorAll('.auth-submit span').forEach(node => { node.textContent = 'Đang xử lý…'; });
      authForm.elements.password.value = '';
      authForm.elements.confirm_password.value = '';
      if (browser && mode === 'login') {
        try {
          await browser.submit('login', {username, password});
        } catch (error) {
          authPending = false;
          authForm.querySelector('.auth-submit').disabled = false;
          setAuthMode('login');
          showAuthError(error.message || 'Chưa thể đăng nhập. Vui lòng thử lại.');
        }
        return;
      }
      emit({type:'auth_submit', mode, username, password, confirm_password:confirm,full_name:authForm.elements.full_name.value});
    };
    const onAuthBackdrop = event => {
      if (event.target !== authDialog) return;
      const box = authDialog.getBoundingClientRect();
      if (event.clientX < box.left || event.clientX > box.right || event.clientY < box.top || event.clientY > box.bottom) closeAuth();
    };
    if (authDialog && authForm) {
      authForm.addEventListener('submit', onAuthSubmit);
      authDialog.addEventListener('click', onAuthBackdrop);
      authDialog.querySelector('[name="username"]').value = data.auth_username || oldAuthUsername;
      if (data.auth_open || oldAuthOpen) {
        openAuth(data.auth_open ? data.auth_mode : oldAuthMode);
        if (data.auth_error) showAuthError(data.auth_error);
        if (oldAuthPending && !data.auth_open) {
          authPending = true;
          authForm.querySelector('.auth-submit').disabled = true;
          authForm.querySelectorAll('.auth-submit span').forEach(node => { node.textContent = 'Đang xử lý…'; });
        }
      }
    }
  // Auto-scroll message-feed internally to latest message while preserving manual scroll-up
  const scrollTimers = [];
  const scrollToLatest = (smooth = true) => {
    try {
      const feed = app.querySelector('.message-feed');
      if (feed) {
        feed.scrollTo({ top: feed.scrollHeight, behavior: smooth ? 'smooth' : 'auto' });
      }
    } catch (_) {
      try {
        const feed = app.querySelector('.message-feed');
        if (feed) feed.scrollTop = feed.scrollHeight;
      } catch (_) {}
    }
  };
  const scheduleScroll = (smooth, delay) => {
    scrollTimers.push(setTimeout(() => scrollToLatest(smooth), delay));
  };
  const feedEl = app.querySelector('.message-feed');
  const newMsgCount = app.querySelectorAll('.user-message, .assistant-message').length;
  const hasNewActivity = !sameConversation || newMsgCount > oldMsgCount || (busy && !oldBusy);
  const preserveManualScroll = Boolean(
    sameConversation && oldFeedScroll && (!oldFeedScroll.atBottom || !hasNewActivity)
  );
  if (preserveManualScroll && feedEl) {
    feedEl.scrollTop = oldFeedScroll.scrollTop;
  } else if (app.dataset.view === 'chat') {
    scheduleScroll(false, 40);
    scheduleScroll(false, 150);
  }

  // Responses are already complete and validated. Show all text immediately;
  // replaying it character by character adds minutes to long legal quotations.
  app.querySelectorAll('.assistant-message[data-typing]').forEach(message => {
    message.classList.remove('is-typing');
    message.removeAttribute('data-typing');
  });

  // Dynamic progress cycling while assistant is busy (unless backend supplies live stage)
  let thinkingTimer;
  if (busy) {
    if (!preserveManualScroll) {
      scheduleScroll(true, 150);
    }
    const thinkingText = app.querySelector('#vl-thinking-text');
    if (thinkingText && !thinkingText.dataset.stage) {
      const steps = [
        "Đang tra cứu cơ sở dữ liệu pháp luật lao động...",
        "Đang phân tích và đối soát căn cứ pháp lý...",
        "Đang trích xuất điều khoản và chế tài...",
        "Đang tổng hợp lập luận và soạn thảo tư vấn...",
      ];
      let stepIdx = 0;
      thinkingTimer = setInterval(() => {
        stepIdx = (stepIdx + 1) % steps.length;
        if (thinkingText && app.contains(thinkingText) && !thinkingText.dataset.stage) {
          thinkingText.textContent = steps[stepIdx];
        } else {
          clearInterval(thinkingTimer);
        }
      }, 2400);
    }
  }

  const formatBytes = bytes => {
    if (bytes < 1024) return bytes + ' B';
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
    return (bytes / (1024 * 1024)).toFixed(1) + ' MB';
  };

  const draftKey = 'vietlaborai-draft:' + data.conversation_id;
  const composers = app.querySelectorAll('.composer');
  const attachmentCleanups = [];

  composers.forEach(form => {
    const input = form.querySelector('#vl-question') || form.querySelector('textarea');
    const counter = form.querySelector('.counter');
    const fileInput = form.querySelector('.vl-file-input');
    const attachBtn = form.querySelector('[data-attach-btn]');
    const bar = form.querySelector('.composer-attachment-bar');
    const previewName = form.querySelector('.preview-name');
    const previewSize = form.querySelector('.preview-size');
    const previewRemove = form.querySelector('.preview-remove');

    let formAttachment = null;
    let activeReader = null;
    let attachmentRevision = 0;
    let disposed = false;
    const cancelRead = () => {
      attachmentRevision++;
      const reader = activeReader;
      activeReader = null;
      if (reader && reader.readyState === 1) reader.abort();
    };
    attachmentCleanups.push(() => { disposed = true; cancelRead(); formAttachment = null; });

    if (input) {
      try {
        const specificDraft = input.id ? previousDrafts[input.id] : '';
        if (sameConversation && (specificDraft || previousDraft)) {
          input.value = specificDraft || previousDraft;
        } else {
          input.value = sessionStorage.getItem(draftKey) || '';
        }
      } catch (_) {}

      const updateCounter = () => {
        if (counter) counter.textContent = input.value.length + '/2000';
        try { sessionStorage.setItem(draftKey, input.value); } catch (_) {}
      };
      input.addEventListener('input', updateCounter);
      updateCounter();

      const submit = event => {
        if (event) event.preventDefault();
        if (activeReader) {
          toast('Đang đọc tệp đính kèm. Vui lòng chờ trước khi gửi.');
          return;
        }
        const text = input.value.trim();
        const att = formAttachment;
        if ((!text && !att) || sent || busy) {
          if (!text && !att) input.focus();
          return;
        }
        input.value = '';
        formAttachment = null;
        if (fileInput) fileInput.value = '';
        if (bar) bar.style.display = 'none';
        updateCounter();

        // Switch to chat view if on home or another view
        app.dataset.view = 'chat';
        app.querySelectorAll('.nav-item').forEach(btn => {
          const isActive = btn.dataset.view === 'chat';
          btn.classList.toggle('active', isActive);
          if (isActive) btn.setAttribute('aria-current', 'page');
          else btn.removeAttribute('aria-current');
        });

        scrollToLatest(true);
        emit({type: 'query', text, attachment: att});
      };

      form.addEventListener('submit', submit);
      input.addEventListener('keydown', event => {
        if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
          submit(event);
        }
      });
    }

    if (attachBtn && fileInput) {
      attachBtn.addEventListener('click', e => {
        e.preventDefault();
        if (!busy) fileInput.click();
      });

      fileInput.addEventListener('change', () => {
        const file = fileInput.files && fileInput.files[0];
        if (!file) return;
        cancelRead();
        formAttachment = null;
        if (bar) bar.style.display = 'none';

        if (file.size > 15 * 1024 * 1024) {
          toast('Tệp đính kèm vượt quá giới hạn 15MB. Vui lòng chọn tệp nhỏ hơn.');
          fileInput.value = '';
          return;
        }

        const nameLower = file.name.toLowerCase();
        const allowed = ['.pdf', '.docx', '.txt'];
        if (!allowed.some(ext => nameLower.endsWith(ext))) {
          toast(nameLower.endsWith('.doc')
            ? 'Tệp Word định dạng cũ (.doc) chưa được hỗ trợ. Vui lòng lưu lại dưới dạng .docx hoặc .pdf.'
            : 'Chỉ hỗ trợ tệp văn bản .PDF, .DOCX hoặc .TXT');
          fileInput.value = '';
          return;
        }

        const reader = new FileReader();
        activeReader = reader;
        if (previewName) previewName.textContent = file.name;
        if (previewSize) previewSize.textContent = 'Đang đọc tệp…';
        if (bar) bar.style.display = 'block';
        const revision = attachmentRevision;
        const isCurrent = () => !disposed && revision === attachmentRevision && activeReader === reader;
        reader.onload = () => {
          if (!isCurrent()) return;
          activeReader = null;
          formAttachment = {
            name: file.name,
            size: file.size,
            type: file.type || 'application/octet-stream',
            data: reader.result,
          };
          if (previewName) previewName.textContent = file.name;
          if (previewSize) previewSize.textContent = formatBytes(file.size);
          if (bar) bar.style.display = 'block';
          toast('Đã đính kèm: ' + file.name);
          if (input) input.focus();
        };
        reader.onerror = () => {
          if (!isCurrent()) return;
          activeReader = null;
          fileInput.value = '';
          if (bar) bar.style.display = 'none';
          toast('Không thể đọc tệp đã chọn. Vui lòng thử lại.');
        };
        reader.onabort = () => {
          if (isCurrent()) activeReader = null;
        };
        reader.readAsDataURL(file);
      });
    }

    if (previewRemove) {
      previewRemove.addEventListener('click', e => {
        e.preventDefault();
        cancelRead();
        formAttachment = null;
        if (fileInput) fileInput.value = '';
        if (bar) bar.style.display = 'none';
      });
    }
  });

  const dialog = app.querySelector('.info-dialog');
  const showDialog = (title, markup, history = false) => {
    dialog.toggleAttribute('data-history', history);
    dialog.querySelector('h2').textContent = title;
    dialog.querySelector('.dialog-body').innerHTML = markup;
    dialog.showModal();
  };
  const showHistory = () => showDialog('Lịch sử trò chuyện', app.querySelector('#history-content').innerHTML, true);
  if (app.dataset.view === 'chat' && (data.open_history || historyWasOpen)) showHistory();
  const supportEmail = String(data.support_email || '').trim();
  const contact = /^[^\s@<>?,;:&%]+@[^\s@<>?,;:&%]+\.[^\s@<>?,;:&%]+$/u.test(supportEmail)
    ? `<p>Bạn có thể gửi yêu cầu hỗ trợ hoặc yêu cầu liên quan đến dữ liệu cá nhân tới <a href="mailto:${encodeURIComponent(supportEmail).replace('%40', '@')}">${esc(supportEmail)}</a>.</p>`
    : '';
  const dialogs = {
    guide:['Hướng dẫn sử dụng','<p>Nhập câu hỏi về luật lao động hoặc tải lên hợp đồng (.pdf, .docx, .txt) rồi bấm <strong>Gửi câu hỏi</strong>. Enter để gửi, Shift + Enter để xuống dòng.</p><p>Bạn cũng có thể chọn câu hỏi gợi ý. Nếu trợ lý cần thêm dữ kiện, chọn câu trả lời phù hợp hoặc nhập thông tin bổ sung.</p><p>Mở <strong>Căn cứ pháp lý</strong> để xem điều khoản và nguồn văn bản. Trong trang Trợ lý AI, mở <strong>Lịch sử</strong> để tiếp tục trò chuyện.</p>'],
    attachment:['Đính kèm văn bản','<p>Trợ lý hỗ trợ đọc trực tiếp các tệp hợp đồng, quyết định, thỏa thuận dạng <strong>.PDF, .DOCX hoặc .TXT</strong> (tối đa 15MB). PDF tối đa 100 trang và không đặt mật khẩu; ảnh scan được nhận dạng bằng OCR tối đa 10 trang. Mỗi lượt đọc tối đa 15.000 ký tự; hãy chia nhỏ văn bản dài để rà soát đầy đủ.</p><p>Bấm vào nút <strong>Đính kèm văn bản</strong> (biểu tượng kẹp giấy) tại ô nhập liệu để tải tệp lên đối chiếu và rà soát pháp luật.</p>'],
    policy:['Chính sách sử dụng và dữ liệu','<p>Khi bạn đăng ký, VietLaborAI dùng tên và email để quản lý tài khoản. Supabase Auth gửi email xác minh và khôi phục mật khẩu. Quản trị viên được phân quyền có thể xem hồ sơ và trạng thái tài khoản.</p><p>Lịch sử của khách nằm trong phiên đang mở. Sau khi đăng nhập, cuộc trò chuyện được lưu trên Supabase theo tài khoản của bạn. Trình duyệt dùng cookie để giữ đăng nhập khi tải lại hoặc mở lại trang. Trên máy dùng chung, hãy đăng xuất khi dùng xong. Với tệp đính kèm, lịch sử có thể chứa tên tệp, kích thước, loại tệp và nội dung được trích lại trong câu trả lời. Trong <strong>Quản lý dữ liệu của tôi</strong>, bạn có thể xuất lịch sử ra JSON hoặc xóa lịch sử đã lưu.</p><p>Khi bạn đăng nhập và gửi câu hỏi cho AI, hệ thống có thể ghi mã tài khoản, thời điểm, thời gian xử lý và trạng thái thành công để thống kê hoạt động.</p><p>Quản trị viên đọc được lời nhận xét bạn gửi. Câu hỏi và câu trả lời được đính kèm khi bạn chọn chia sẻ. Xóa lịch sử trò chuyện và xóa phản hồi là hai thao tác riêng. Bạn có thể thu hồi nội dung đã chia sẻ hoặc xóa cả phản hồi trong mục quản lý dữ liệu. Việc thu hồi áp dụng cho dữ liệu còn trên hệ thống.</p>' + contact],
    terms:['Điều khoản sử dụng','<p>VietLaborAI hỗ trợ tra cứu pháp luật lao động và bảo hiểm xã hội Việt Nam. Khi hỏi, hãy nêu thời điểm xảy ra sự việc, loại hợp đồng và các dữ kiện liên quan. Mở <strong>Căn cứ pháp lý</strong> để kiểm tra điều, khoản và thời gian áp dụng. Khi đọc văn bản hợp nhất, đối chiếu ngày có hiệu lực của phần sửa đổi với ngày xảy ra sự việc. Nếu câu trả lời dẫn thông báo về quy định sắp có hiệu lực, hãy kiểm tra bản luật đã công bố trước khi áp dụng.</p><p>Hãy che số định danh, địa chỉ, chữ ký và thông tin của người khác trước khi gửi hợp đồng. Nếu phát hiện trích dẫn sai, dùng nút phản hồi dưới câu trả lời và ghi rõ điều khoản cần kiểm tra. Với quyết định ảnh hưởng đến quyền lợi cụ thể, bạn có thể mang văn bản gốc cùng hồ sơ đến cơ quan có thẩm quyền hoặc người tư vấn chuyên môn.</p>'],
    contact:['Liên hệ',contact + '<p>Sau khi đăng nhập, bạn có thể gửi góp ý trong mục <strong>Phản hồi</strong> của ứng dụng.</p>'],
    feedback:['Phản hồi','<form class="feedback-form"><label for="vl-feedback">Góp ý về giao diện hoặc câu trả lời</label><textarea id="vl-feedback" required maxlength="1000" placeholder="Nhập góp ý của bạn..."></textarea><button class="send" type="submit">Gửi phản hồi</button></form>'],
  };
  const escapeHtml = esc;
  // Builds a printable consultation document from the already-rendered (and
  // server-escaped) answer. Only the user's question is raw text, so it is
  // escaped here.
  const exportAnswer = messageId => {
    const article = app.querySelector(`[data-export="${CSS.escape(messageId)}"]`)?.closest('.assistant-message');
    if (!article) return;
    const index = data.messages.findIndex(msg => msg.id === messageId);
    const question = index > 0
      ? [...data.messages.slice(0, index)].reverse().find(msg => msg.role === 'user')?.content || ''
      : '';
    const answerHtml = article.querySelector('.answer-markdown')?.innerHTML || '';
    const coverage = article.querySelector('.coverage')?.outerHTML || '';
    const citations = [...article.querySelectorAll('.citation')].map(card => {
      const title = card.closest('.citation-group')?.querySelector('.citation-doc-title')?.textContent
        || card.querySelector('summary strong')?.textContent || '';
      const badge = card.querySelector('.citation-provision-label')?.textContent
        || card.querySelector('summary small')?.textContent || '';
      const heading = card.querySelector('div > p')?.textContent || '';
      const excerpt = card.querySelector('blockquote')?.textContent || '';
      const link = card.querySelector('.citation-links a')?.getAttribute('href') || '';
      return `<li><strong>${escapeHtml(title)}</strong> — ${escapeHtml(badge)}`
        + (heading ? `<div class="heading">${escapeHtml(heading)}</div>` : '')
        + (excerpt ? `<blockquote>${escapeHtml(excerpt)}</blockquote>` : '')
        + (link ? `<div class="link">Nguồn: ${escapeHtml(link)}</div>` : '')
        + '</li>';
    }).join('');
    const stamp = new Date().toLocaleString('vi-VN');
    const doc = `<!doctype html><html lang="vi"><head><meta charset="utf-8">
<title>Bản tư vấn pháp luật lao động - VietLabor AI</title>
<style>
  @page { size: A4; margin: 18mm 16mm; }
  body { font: 12.5pt/1.55 "Times New Roman", Georgia, serif; color: #1d1d27; max-width: 760px; margin: 24px auto; padding: 0 16px; }
  header { border-bottom: 3px solid #A5121B; padding-bottom: 10px; margin-bottom: 18px; }
  header h1 { margin: 0; font-size: 20pt; color: #A5121B; }
  header .meta { font-size: 10pt; color: #6b5f52; margin-top: 4px; }
  h2 { font-size: 13.5pt; color: #A5121B; border-bottom: 1px solid #e7d9c4; padding-bottom: 4px; margin-top: 22px; }
  .question { background: #faf6ee; border-left: 4px solid #D6A43B; padding: 10px 14px; white-space: pre-wrap; }
  table { border-collapse: collapse; width: 100%; } td, th { border: 1px solid #d9c9b0; padding: 4px 8px; }
  ol.citations li { margin-bottom: 10px; } .heading { font-style: italic; }
  blockquote { margin: 6px 0 0; padding: 6px 12px; background: #f7f4ee; border-left: 3px solid #cbb89b; font-size: 11pt; }
  .link { font-size: 9.5pt; color: #6b5f52; word-break: break-all; }
  footer { margin-top: 28px; padding-top: 10px; border-top: 1px solid #e7d9c4; font-size: 9.5pt; color: #6b5f52; }
</style></head><body>
<header><h1>BẢN TƯ VẤN PHÁP LUẬT LAO ĐỘNG</h1><div class="meta">VietLabor AI — Trợ lý tra cứu pháp luật lao động Việt Nam • Xuất lúc ${escapeHtml(stamp)}</div></header>
${question ? `<h2>Câu hỏi / tình huống</h2><div class="question">${escapeHtml(question)}</div>` : ''}
<h2>Nội dung tư vấn</h2>${answerHtml}${coverage}
${citations ? `<h2>Căn cứ pháp lý</h2><ol class="citations">${citations}</ol>` : ''}
<footer>Nội dung do hệ thống AI tổng hợp từ văn bản pháp luật trong cơ sở dữ liệu, chỉ mang tính tham khảo và không thay thế ý kiến tư vấn của luật sư hoặc cơ quan nhà nước có thẩm quyền. Luôn đối chiếu với văn bản pháp luật gốc.</footer>
</body></html>`;
    const win = window.open('', '_blank');
    if (win) {
      win.document.open();
      win.document.write(doc);
      win.document.close();
      win.focus();
      setTimeout(() => win.print(), 300);
      toast('Chọn "Lưu dưới dạng PDF" trong hộp thoại in để tải bản tư vấn.');
    } else {
      // Popup blocked: download the same document as an HTML file instead.
      const url = URL.createObjectURL(new Blob([doc], {type: 'text/html;charset=utf-8'}));
      const link = document.createElement('a');
      link.href = url;
      link.download = `ban-tu-van-vietlabor-${Date.now()}.html`;
      document.body.appendChild(link);
      link.click();
      link.remove();
      setTimeout(() => URL.revokeObjectURL(url), 2000);
      toast('Trình duyệt chặn cửa sổ in, đã tải bản tư vấn dạng HTML.');
    }
  };
  const onClick = async event => {
    const button = event.target.closest('button');
    if (!button || !app.contains(button)) return;
    if (button.hasAttribute('data-portal')) emit({type:'portal_route',view:button.dataset.portal});
    else if (button.hasAttribute('data-auth-open')) openAuth(button.dataset.authOpen);
    else if (button.hasAttribute('data-auth-mode')) setAuthMode(button.dataset.authMode);
    else if (button.hasAttribute('data-auth-close')) closeAuth();
    else if (button.hasAttribute('data-auth-password')) {
      const field = authDialog?.querySelector('[name="password"]');
      if (field) {
        const reveal = field.type === 'password';
        field.type = reveal ? 'text' : 'password';
        button.textContent = reveal ? 'Ẩn' : 'Hiện';
        button.setAttribute('aria-label', reveal ? 'Ẩn mật khẩu' : 'Hiện mật khẩu');
      }
    }
    else if (button.hasAttribute('data-view')) {
      const targetView = button.dataset.view;
      showView(targetView);
      emit({type:'navigate', view:targetView});
    }
    else if (button.hasAttribute('data-query')) {
      app.dataset.view = 'chat';
      app.querySelectorAll('.nav-item').forEach(btn => {
        const isActive = btn.dataset.view === 'chat';
        btn.classList.toggle('active', isActive);
        if (isActive) btn.setAttribute('aria-current', 'page');
        else btn.removeAttribute('aria-current');
      });
      scrollToLatest(true);
      emit({type:'query', text:button.dataset.query});
    }
    else if (button.hasAttribute('data-reattach')) {
      const index = data.messages.findIndex(message => message.id === button.dataset.reattach);
      const question = index > 0 ? data.messages[index - 1] : null;
      const composer = app.querySelector('[data-pane="chat"] .composer');
      const input = composer?.querySelector('textarea');
      if (!input || question?.role !== 'user') return;
      if (!input.value.trim()) {
        input.value = question.content;
        input.dispatchEvent(new window.Event('input', {bubbles: true}));
      }
      composer.querySelector('.vl-file-input')?.click();
    }
    else if (button.hasAttribute('data-event')) {
      if (button.dataset.event === 'new_chat') {
        app.dataset.view = 'chat';
        app.querySelectorAll('.sidebar-conv-row').forEach(row => row.classList.remove('active'));
      }
      emit(button.dataset.event === 'regenerate'
        ? {type:'regenerate', id:button.dataset.answerId}
        : {type:button.dataset.event});
    }
    else if (button.hasAttribute('data-conversation')) {
      const targetConv = button.dataset.conversation;
      if (dialog.open && dialog.hasAttribute('data-history')) dialog.close();
      app.querySelectorAll('.sidebar-conv-row').forEach(row => {
        const hasBtn = row.querySelector('[data-conversation]')?.dataset.conversation === targetConv;
        row.classList.toggle('active', Boolean(hasBtn));
      });
      app.dataset.view = 'chat';
      setTimeout(() => scrollToLatest(false), 50);
      emit({type:'switch', id:targetConv});
    }
    else if (button.hasAttribute('data-delete')) {
      event.preventDefault();
      event.stopPropagation();
      const deleteId = button.dataset.delete;
      if (deleteId === 'all') {
        const prompt = 'Bạn có chắc chắn muốn xóa toàn bộ lịch sử trò chuyện không?';
        if (!window.confirm(prompt)) {
          return;
        }
      }
      const row = button.closest('.sidebar-conv-row');
      if (row) {
        row.style.opacity = '0.35';
        row.style.pointerEvents = 'none';
      }
      emit({type:'delete', id:deleteId});
    }
    else if (button.hasAttribute('data-feedback')) {
      const id=button.dataset.message;
      const index=data.messages.findIndex(m=>m.id===id);
      const answer=index>=0?data.messages[index].content:'';
      const question=index>0?[...data.messages.slice(0,index)].reverse().find(m=>m.role==='user')?.content||'':'';
      showDialog('Gửi phản hồi',`<form class="feedback-form" data-message="${escapeHtml(id)}" data-rating="${escapeHtml(button.dataset.feedback)}"><label for="vl-feedback">Góp ý của bạn</label><textarea id="vl-feedback" maxlength="2000" placeholder="Mô tả điều cần cải thiện..."></textarea><details><summary>Xem trước đoạn có thể chia sẻ</summary><p><strong>Câu hỏi:</strong> ${escapeHtml(question.slice(0,4000))}</p><p><strong>Câu trả lời:</strong> ${escapeHtml(answer.slice(0,12000))}</p></details><label class="feedback-consent"><input type="checkbox" name="share_consent"> Tôi cho phép quản trị viên xem đoạn câu hỏi và câu trả lời trên để xử lý phản hồi.</label><p class="muted">Không chọn: chỉ gửi đánh giá và góp ý, không gửi nội dung chat.</p><button class="send" type="submit">Gửi phản hồi</button></form>`);
    }
    else if (button.hasAttribute('data-mobile-menu')) app.classList.toggle('menu-open');
    else if (button.classList.contains('dialog-close')) {
      dialog.close();
      dialog.classList.remove('template-dialog-view');
    }
    else if (button.hasAttribute('data-template')) {
      const templateId = button.dataset.template;
      const templatesScript = app.querySelector('#vl-templates-data');
      if (templatesScript) {
        try {
          const templates = JSON.parse(templatesScript.textContent);
          const item = templates.find(t => t.id === templateId);
          if (item) {
            const safeTitle = esc(item.title);
            const safeDesc = esc(item.summary ?? item.desc ?? '');
            const safeCat = esc(item.tag ?? item.cat ?? '');
            const safeBadge = esc(item.basis ?? item.badge ?? '');
            const safeId = esc(item.id);
            const safeQuery = esc(item.query);
            const safeContent = esc(item.content);
            const modalMarkup = `
              <div class="template-modal-body" data-template-title="${safeTitle}">
                <div class="template-modal-meta">
                  <span class="template-modal-tag">${safeCat}</span>
                  <span class="template-modal-basis">${safeBadge}</span>
                </div>
                <p class="template-modal-desc">${safeDesc}</p>
                <div class="template-modal-toolbar">
                  <button class="btn-copy-template" data-tpl-copy="${safeId}">
                    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M8 4v12a2 2 0 0 0 2 2h8a2 2 0 0 0 2-2V7.242a2 2 0 0 0-.602-1.43L16.083 2.57A2 2 0 0 0 14.685 2H10a2 2 0 0 0-2 2z"/><path d="M16 18v2a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V9a2 2 0 0 1 2-2h2"/></svg>
                    <span>Sao chép toàn bộ mẫu</span>
                  </button>
                  <button class="btn-ai-fill" data-query="${safeQuery}">
                    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 11.5a8.38 8.38 0 0 1-.9 3.8 8.5 8.5 0 0 1-7.6 4.7 8.38 8.38 0 0 1-3.8-.9L3 21l1.9-5.7a8.38 8.38 0 0 1-.9-3.8 8.5 8.5 0 0 1 4.7-7.6 8.38 8.38 0 0 1 3.8-.9h.5a8.48 8.48 0 0 1 8 8v.5z"/></svg>
                    <span>Nhờ AI điền thông tin</span>
                  </button>
                </div>
                <div class="template-pre-wrapper">
                  <pre class="template-pre">${safeContent}</pre>
                </div>
              </div>
            `;
            dialog.classList.add('template-dialog-view');
            showDialog(String(item.title ?? ''), modalMarkup);
          }
        } catch (e) {
          console.error(e);
        }
      }
    }
    else if (button.hasAttribute('data-tpl-copy')) {
      const pre = dialog.querySelector('.template-pre');
      if (pre) {
        try {
          await navigator.clipboard.writeText(pre.textContent);
          toast('Đã sao chép toàn bộ mẫu văn bản vào bộ nhớ tạm!');
        } catch (_) {
          const range = document.createRange();
          range.selectNodeContents(pre);
          const sel = window.getSelection();
          sel.removeAllRanges();
          sel.addRange(range);
          toast('Đã bôi đen toàn bộ mẫu. Nhấn Ctrl+C để sao chép.');
        }
      }
    }
    else if (button.classList.contains('btn-ai-fill')) {
      dialog.close();
      dialog.classList.remove('template-dialog-view');
      app.dataset.view = 'chat';
      app.querySelectorAll('.nav-item').forEach(btn => {
        const isActive = btn.dataset.view === 'chat';
        btn.classList.toggle('active', isActive);
        if (isActive) btn.setAttribute('aria-current', 'page');
        else btn.removeAttribute('aria-current');
      });
      scrollToLatest(true);
      emit({type:'query', text:button.dataset.query});
    }
    else if (button.hasAttribute('data-copy')) {
      const message = data.messages.find(msg => msg.id === button.dataset.copy);
      if (message) {
        try { await navigator.clipboard.writeText(message.content); toast('Đã sao chép câu trả lời.'); }
        catch (_) { toast('Trình duyệt chưa cho phép sao chép. Bạn có thể chọn nội dung và sao chép trực tiếp.'); }
      }
    } else if (button.hasAttribute('data-export')) {
      exportAnswer(button.dataset.export);
    } else if (button.hasAttribute('data-dialog')) {
      const key = button.dataset.dialog;
      if (key === 'history') showHistory();
      else if (dialogs[key]) showDialog(...dialogs[key]);
    }
  };
  if (app) app.addEventListener('click', onClick);
  if (dialog) {
    dialog.addEventListener('click', event => {
      if (event.target === dialog) {
        dialog.close();
        dialog.classList.remove('template-dialog-view');
      }
    });
    dialog.addEventListener('submit', event => {
      if (!event.target.classList.contains('feedback-form')) return;
      event.preventDefault();
      const text = dialog.querySelector('#vl-feedback')?.value?.trim();
      const form=event.target;
      if(form.dataset.message) emit({type:'feedback',id:form.dataset.message,rating:form.dataset.rating,comment:text||'',share_consent:form.querySelector('[name=share_consent]').checked});
      else if (text) emit({type:'general_feedback', text});
      dialog.close();
    });
  }
  const search = app.querySelector('#document-search');
  if (search) search.addEventListener('input', () => {
    const query = search.value.toLocaleLowerCase('vi').normalize('NFD').replace(/[\u0300-\u036f]/g,'').replace(/đ/g,'d');
    let visible = 0;
    app.querySelectorAll('.searchable-documents .document-row').forEach(row => {
      const title = row.textContent.toLocaleLowerCase('vi').normalize('NFD').replace(/[\u0300-\u036f]/g,'').replace(/đ/g,'d');
      row.hidden = !title.includes(query);
      if (!row.hidden) visible++;
    });
    const noRes = app.querySelector('.no-results');
    if (noRes) noRes.hidden = visible > 0;
  });
  if (data.notice) toast(data.notice);
  return () => {
    try {
      attachmentCleanups.forEach(cleanup => cleanup());
      scrollTimers.forEach(timer => clearTimeout(timer));
      if (app) app.removeEventListener('click', onClick);
      if (toastTimer) clearTimeout(toastTimer);
      if (thinkingTimer) clearInterval(thinkingTimer);
      if (authForm) authForm.removeEventListener('submit', onAuthSubmit);
      if (authDialog) {
        authDialog.removeEventListener('click', onAuthBackdrop);
      }
    } catch (_) {}
  };
  } catch (err) {
    console.error('[VietLaborAI] Component error caught in boundary:', err);
    return () => {};
  }
}
