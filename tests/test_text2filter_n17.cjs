// Run after report_n17.py, never copy the private test fixture into source control.
const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const read = path => fs.readFileSync('reports/' + path, 'utf8');
const shared = read('text2filter_n17/Text2Filter_N17_N18_aggregates.html');
const html = read('text2filter_n12/demo/n17.html');
assert(!shared.includes('<script>') && !shared.includes('id="errors"'));
assert.equal(read('text2filter_n12/demo/index.html').split('href="n17.html"').length, 2);
const nodes = {};
function element() {
  return {
    textContent: '', value: '', children: [],
    append(...values) { this.children.push(...values); },
    replaceChildren() { this.children = []; },
  };
}
function get(id) {
  assert(html.includes('id="' + id + '"'));
  return nodes[id] ??= element();
}
get('arm').options = Array.from({length: 7}, element);
get('arm').value = '0';
get('panel').value = '0';
get('diff').value = 'better';
vm.runInNewContext(html.split('<script>')[1].split('</script>')[0], {
  document: {getElementById: get, createElement: element},
});
for (const panel of [0,1,2]) {
  const aggregate = JSON.parse(read('text2filter_n' + (panel===2 ? 23 : 18-panel) + '/aggregate.json'));
  get('panel').value = String(panel);
  get('panel').oninput();
  assert.equal(get('arm').options[3].hidden, panel===1);
  for (let k=0; k<[4,3,7][panel]; ++k) {
    get('arm').value = String(k);
    for (const diff of ['better', 'worse', 'miss', 'all']) {
      get('diff').value = diff;
      get('diff').oninput();
      const n = Number(get('counter').textContent.split(' из ')[1] || 0);
      assert.equal(get('card').children.length, n ? [7,6,10][panel] : 0);
      if (diff === 'all') assert.equal(n,aggregate.clean.base.n);
      if (panel!==2 && !k && ['better','worse'].includes(diff)) {
        assert.equal(n,aggregate.effects.combined[diff === 'better' ? 'wins' : 'losses']);
      }
      if (n>1) {
        get('next').onclick();
        assert(get('counter').textContent.startsWith('2 '));
        get('prev').onclick();
        assert(get('counter').textContent.startsWith('1 '));
      }
    }
  }
}
get('q').value = 'impossible-query-xyz';
get('q').oninput();
assert(get('next').disabled && get('prev').disabled && !get('card').children.length);
console.log('N17–N23 report, navigation, errors and counts OK');
