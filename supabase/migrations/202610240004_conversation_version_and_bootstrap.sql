-- Apply after 003. Adds per-conversation optimistic version tracking, atomic
-- multi-tab message merge inside save_my_conversations, and PII-free admin bootstrap.
begin;

alter table public.conversations
  add column if not exists version bigint not null default 1;

-- Idempotent bootstrap via session/database setting (safe no-op when unset).
insert into public.admin_capabilities(admin_id, manage_administrators)
select id, true from public.profiles
where nullif(lower(trim(coalesce(current_setting('app.bootstrap_admin_email', true), ''))), '') is not null
  and lower(email) = lower(trim(current_setting('app.bootstrap_admin_email', true)))
  and role = 'admin'
  and status = 'active'
  and email_verified
on conflict(admin_id) do update set manage_administrators = true;

create or replace function public.merge_conversation_messages(
  existing_msgs jsonb,
  incoming_msgs jsonb,
  removed_ids jsonb default '[]'::jsonb
) returns jsonb
language plpgsql
immutable
set search_path = ''
as $$
declare
  safe_existing jsonb := case when jsonb_typeof(existing_msgs) = 'array' then existing_msgs else '[]'::jsonb end;
  safe_incoming jsonb := case when jsonb_typeof(incoming_msgs) = 'array' then incoming_msgs else '[]'::jsonb end;
  safe_removed jsonb := case when jsonb_typeof(removed_ids) = 'array' then removed_ids else '[]'::jsonb end;
  msg jsonb;
  inc_msg jsonb;
  mkey text;
  inc_map jsonb := '{}'::jsonb;
  seen jsonb := '{}'::jsonb;
  merged jsonb := '[]'::jsonb;
begin
  for inc_msg in select value from jsonb_array_elements(safe_incoming) loop
    if jsonb_typeof(inc_msg) = 'object' then
      mkey := coalesce(
        nullif(inc_msg->>'id', ''),
        coalesce(inc_msg->>'role', '') || '|' || coalesce(inc_msg->>'timestamp', '') || '|' || md5(coalesce(inc_msg->>'content', ''))
      );
      inc_map := jsonb_set(inc_map, array[mkey], inc_msg, true);
    end if;
  end loop;

  for msg in select value from jsonb_array_elements(safe_existing) loop
    if jsonb_typeof(msg) = 'object' then
      mkey := coalesce(
        nullif(msg->>'id', ''),
        coalesce(msg->>'role', '') || '|' || coalesce(msg->>'timestamp', '') || '|' || md5(coalesce(msg->>'content', ''))
      );
      if not exists (
        select 1 from jsonb_array_elements_text(safe_removed) as r(val) where r.val = mkey
      ) and not (seen ? mkey) then
        seen := jsonb_set(seen, array[mkey], 'true'::jsonb, true);
        if inc_map ? mkey then
          merged := merged || jsonb_build_array(msg || (inc_map -> mkey));
        else
          merged := merged || jsonb_build_array(msg);
        end if;
      end if;
    end if;
  end loop;

  for inc_msg in select value from jsonb_array_elements(safe_incoming) loop
    if jsonb_typeof(inc_msg) = 'object' then
      mkey := coalesce(
        nullif(inc_msg->>'id', ''),
        coalesce(inc_msg->>'role', '') || '|' || coalesce(inc_msg->>'timestamp', '') || '|' || md5(coalesce(inc_msg->>'content', ''))
      );
      if not exists (
        select 1 from jsonb_array_elements_text(safe_removed) as r(val) where r.val = mkey
      ) and not (seen ? mkey) then
        seen := jsonb_set(seen, array[mkey], 'true'::jsonb, true);
        merged := merged || jsonb_build_array(inc_msg);
      end if;
    end if;
  end loop;

  return merged;
end;
$$;

create or replace function public.save_my_conversations(
  changed jsonb,
  deleted text[],
  expected_history_version bigint
) returns void
language plpgsql
security definer
set search_path = ''
as $$
declare
  item jsonb;
  clean_item jsonb;
  removed_ids jsonb;
  existing_payload jsonb;
  existing_version bigint;
  merged_messages jsonb;
  merged_payload jsonb;
  current_version bigint;
begin
  if not public.is_active_user()
     or changed is null or jsonb_typeof(changed) <> 'array'
     or jsonb_array_length(changed) > 5000
     or deleted is null or cardinality(deleted) > 5000
     or expected_history_version is null then
    raise exception 'not permitted';
  end if;

  insert into public.history_versions(owner_id) values (auth.uid()) on conflict do nothing;
  select version into current_version from public.history_versions where owner_id = auth.uid() for update;
  if current_version <> expected_history_version then
    raise exception 'history erased; reload required';
  end if;

  for item in select value from jsonb_array_elements(changed) loop
    if jsonb_typeof(item) <> 'object'
       or item->>'id' is null
       or item->'messages' is null
       or jsonb_typeof(item->'messages') <> 'array' then
      raise exception 'invalid conversation';
    end if;

    removed_ids := case
      when jsonb_typeof(item->'_removed_msg_ids') = 'array' then item->'_removed_msg_ids'
      else '[]'::jsonb
    end;
    clean_item := item - '_removed_msg_ids' - '_expected_version';

    select c.payload, c.version
      into existing_payload, existing_version
      from public.conversations c
     where c.owner_id = auth.uid() and c.id = (clean_item->>'id')
       for update;

    if not found then
      insert into public.conversations(owner_id, id, payload, version, updated_at)
      values (auth.uid(), clean_item->>'id', clean_item, 1, now());
    else
      merged_messages := public.merge_conversation_messages(
        existing_payload->'messages',
        clean_item->'messages',
        removed_ids
      );
      merged_payload := jsonb_set(
        coalesce(existing_payload, '{}'::jsonb) || clean_item,
        '{messages}',
        merged_messages,
        true
      );
      update public.conversations
         set payload = merged_payload,
             version = coalesce(existing_version, 1) + 1,
             updated_at = now()
       where owner_id = auth.uid() and id = (clean_item->>'id');
    end if;
  end loop;

  delete from public.conversations where owner_id = auth.uid() and id = any(deleted);
end;
$$;

revoke all on function
  public.merge_conversation_messages(jsonb, jsonb, jsonb),
  public.save_my_conversations(jsonb, text[], bigint)
from public, anon;

grant execute on function
  public.save_my_conversations(jsonb, text[], bigint)
to authenticated;

notify pgrst, 'reload schema';
commit;
