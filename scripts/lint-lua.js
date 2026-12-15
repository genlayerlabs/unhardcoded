// Use the bundled Lua VM so contributors don't need Lua or LuaRocks.
const fs = require('node:fs');
require('luacheck-browserify');

async function main() {
  // StyLua owns line length and indentation.
  const checker = globalThis.luacheck({ std: 'lua54', max_line_length: false });
  for (const file of process.argv.slice(2)) {
    for (const warning of await checker.queue(fs.readFileSync(file, 'utf8'))) {
      console.error(file, warning);
      process.exitCode = 1;
    }
  }
}

main();
