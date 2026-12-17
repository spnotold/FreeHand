'use strict';
// T3 Linux SEA, in memory for this server process only. Don't change the CLI,
// the update launcher, the assets on disk, or any installed client.
const fs = require('node:fs');
const path = require('node:path');
const sea = require('node:sea');
const {spawnSync} = require('node:child_process');
const {syncBuiltinESMExports} = require('node:module');
const key = 'freehand.local/nextPrompt';
function unique(s, pattern) {
  const hits = [...s.matchAll(pattern)];
  if (hits.length !== 1) throw new Error('incompatible adapter');
  return hits[0];
}
function transform(src) {
  // Ignore protocol schemas: having a type is not the same as projecting it.
  const from = src.indexOf('`AcpAdapterV2.openSession`');
  const to = src.indexOf('`AcpAdapterV2.startTurn.transition`',from);
  if (from<0 || to<from || to-from>350000 || from!==src.lastIndexOf('`AcpAdapterV2.openSession`')) return {mode:'unknown-build'};
  let s=src.slice(from,to);
  if (s.includes('prompt_suggestion.updated') && s.includes('prompt_suggestions_update')) return {mode:'native'};
  if (/prompt_?suggest|__fhNext/i.test(s) || !src.includes('`prompt_suggestions_update`') ||
      !src.includes('`prompt_suggestion.updated`') || !src.includes('clientCapabilities?.session,notices:')) return {mode:'skip'};
  if (!['isCompactionMessage(', 'acpIsAppOwnedWakeTurn(', 'acpIsProviderContinuationMessage(', 'emitProviderEvent=', 'initialProviderItemIdentityVersion'].every(k=>s.includes(k))) return {mode:'skip'};
  const [entry,input] = unique(s,/`AcpAdapterV2\.openSession`\)\(function\*\(([\w$]+)\)\{/g);
  const [,owner] = unique(s,/providerNativeId=[\w$]+=>acpProviderItemNativeId\(\{instanceId:([\w$]+)\.instanceId,/g);
  const [,driver] = unique(s,/emitProviderEvent\(\{type:`steer\.updated`,driver:([\w$]+),threadId:/g);
  const [cap] = unique(s,/clientCapabilities:\{(?=fs:\{readTextFile:)/g);
  const [start,ctx] = unique(s,/yield\*followPrompt\(([\w$]+),(?=[\w$]+=>[\w$]+===void 0\?sendPromptWhenIdle\()/g);
  const [send] = unique(s,/\.prompt\(\{prompt:[\w$]+\.prompt(?=\},[\w$]+\),[\w$]+\):)/g);
  const [check,raw] = unique(s,/if\(sessionUpdateIsReplay\(([\w$]+)\)\)\{/g);
  // Only the registered 'freehand' instance. Keep just the most recent route,
  // since an optional prediction normally arrives AFTER turn.terminal.
  const head = `
    const __fhNext = ${owner}.instanceId === 'freehand', __fhNextFlag = ${input}.promptSuggestions;
    let __fhNextRoute = null;
  `;
  // Per-turn opt-in. Never put metadata in the user's text or conversation.
  const request = `
    let __fhNextArgs = {};
    if (__fhNext) {
      __fhNextRoute = null;
      try {
        const {appThread:app,threadId,runId,message} = ${ctx}.input;
        if (app.lineage.relationshipToParent !== 'subagent' && app.delegatedFrom == null &&
            !isCompactionMessage(message) && !acpIsAppOwnedWakeTurn(message) &&
            !acpIsProviderContinuationMessage(message) && __fhNextFlag && (yield*__fhNextFlag) === true) {
          const ticket=globalThis.crypto.randomUUID();
          __fhNextRoute = {threadId,runId,ticket,sessionId:${ctx}.nativeThreadId};
          __fhNextArgs = {_meta:{'${key}':ticket}};
        }
      } catch {}
    }
  `;
  const receive = `
    if (__fhNext && ${raw}.update?.sessionUpdate === 'prompt_suggestions_update') {
      const route = __fhNextRoute, upd = ${raw}.update;
      if (!route || sessionUpdateIsReplay(${raw}) || ${raw}.sessionId !== route.sessionId) return;
      const tag=upd._meta?.['${key}'];
      if (tag != null && tag !== route.ticket) return;
      const parts = upd.suggestions?.[0]?.prompt;
      const text = Array.isArray(parts) && parts.length === 1 && parts[0]?.type === 'text' &&
        typeof parts[0].text === 'string' ? parts[0].text.trim() : '';
      if (text && text.length <= 320 && !/[\\r\\n\\0]/.test(text) && (yield*__fhNextFlag) === true && __fhNextRoute===route) {
        __fhNextRoute=null;
        yield*emitProviderEvent({type:'prompt_suggestion.updated',driver:${driver},threadId:route.threadId,runId:route.runId,text});
      }
      return;
    }
  `;
  s = s.replace(entry,()=>entry+head)
       .replace(cap,()=>cap+`...(__fhNext ? {session:{promptSuggestions:{_meta:{'${key}':1}}}} : {}),`)
       .replace(start,()=>request+start).replace(send,()=>send+',...__fhNextArgs')
       .replace(check,()=>receive+check);
  return {mode:'local',code:src.slice(0,from)+s+src.slice(to)};
}
function load() {
  if (!sea.isSea()) return;
  const assets = sea.getAssetKeys().filter(k=>/^runtimeLayer-[\w-]+\.mjs$/.test(k));
  if(assets.length!==1) return console.error('[fh-next] unknown layout, stock T3');
  const name=assets[0];
  const old=sea.getRawAsset;
  const result=transform(sea.getAsset(name,'utf8'));
  if (result.mode!=='local') return console.error('[fh-next] '+result.mode+', stock T3');
  const check=spawnSync(path.join(require('node:os').homedir(),'.local/bin/node'),['--input-type=module','--check'],{
    input:result.code,stdio:['pipe','ignore','ignore'],timeout:3000,env:{PATH:'/usr/bin:/bin'}});
  if(check.status!==0) return console.error('[fh-next] syntax check unavailable, stock T3');
  const bytes=new TextEncoder().encode(result.code);
  sea.getRawAsset = function(asset) {
    if (asset !== name) return old(asset);
    sea.getRawAsset=old;
    syncBuiltinESMExports();
    console.error('[fh-next] Freehand ACP enabled in memory');
    return bytes.buffer;
  };
  syncBuiltinESMExports();
}
module.exports={load,transform};
