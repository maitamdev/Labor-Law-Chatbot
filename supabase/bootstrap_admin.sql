-- Run once in the SQL Editor after replacing the placeholder with a verified user UUID.
do $bootstrap$
declare
  target uuid := 'UUID_DA_XAC_MINH';
begin
  lock table public.admin_capabilities in share row exclusive mode;
  if exists (select 1 from public.admin_capabilities where manage_administrators) then
    raise exception 'Đã có quản trị viên chính';
  end if;
  update public.profiles p set role = 'admin'
  from auth.users u
  where p.id = target and u.id = p.id and p.status = 'active'
    and p.email_verified and u.email_confirmed_at is not null;
  if not found then
    raise exception 'Kiểm tra lại UUID, trạng thái và xác minh email';
  end if;
  insert into public.admin_capabilities(admin_id, manage_administrators) values (target, true)
    on conflict (admin_id) do update set manage_administrators = true;
  insert into public.admin_audit(action, target_id) values ('administrator.bootstrap', target::text);
end;
$bootstrap$;
