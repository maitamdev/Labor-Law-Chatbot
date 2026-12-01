-- Keep migration 004's merge and legacy payload support. Serialize version checks
-- with all saves and history erasures on the same owner's history_versions row.
begin;

alter function public.save_my_conversations(jsonb, text[], bigint)
  rename to save_my_conversations_merged;
revoke all on function public.save_my_conversations_merged(jsonb, text[], bigint)
  from public, anon, authenticated;

create function public.save_my_conversations(changed jsonb, deleted text[], expected_history_version bigint)
returns void language plpgsql security definer set search_path = '' as $$
declare
  owner uuid := auth.uid();
  item jsonb;
  stored_version bigint;
  history_version bigint;
begin
  if not public.is_active_user() or jsonb_typeof(changed) is distinct from 'array'
     or jsonb_array_length(changed) > 5000 then
    raise exception 'not permitted';
  end if;
  insert into public.history_versions(owner_id) values (owner) on conflict do nothing;
  select version into history_version from public.history_versions where owner_id = owner for update;
  if history_version is distinct from expected_history_version then
    raise exception 'history erased; reload required';
  end if;
  for item in select value from jsonb_array_elements(changed) where value ? '_expected_version' loop
    select version into stored_version from public.conversations
      where owner_id = owner and id = (item->>'id') for update;
    -- Zero is an insert. Positive values identify the exact row seen before merging.
    if jsonb_typeof(item->'_expected_version') is distinct from 'number'
       or (item->'_expected_version') <> to_jsonb(coalesce(stored_version, 0)) then
      raise exception 'conversation changed; reload required';
    end if;
  end loop;
  perform public.save_my_conversations_merged(changed, deleted, expected_history_version);
end;
$$;

revoke all on function public.save_my_conversations(jsonb, text[], bigint) from public, anon;
grant execute on function public.save_my_conversations(jsonb, text[], bigint) to authenticated;
notify pgrst, 'reload schema';
commit;
