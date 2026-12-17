// Systemd loads this only for t3code.service. The launcher passes the option to
// each new `t3 serve`, including a downloaded upgrade. Never export it to agents.
if (process.argv[2] !== '__service-launcher') {
  const option = process.env.NODE_OPTIONS;
  // The existing T3 launcher may refer to this file through a compatibility symlink.
  if (option?.startsWith('--require=')) {
    try {
      if (require('node:fs').realpathSync(option.slice(10)) === __filename) delete process.env.NODE_OPTIONS;
    } catch { /* preserve unrelated options */ }
  }
  if (process.argv[2] === 'serve' && process.execPath.endsWith('/t3')) {
    try { if (require('node:fs').existsSync(require('node:os').homedir()+'/.freehand/t3-next-prompt/active.env')) require('./adapter.cjs').load(); }
    catch { process.stderr.write('[fh-next] skipped, using stock T3\n'); }
  }
}
