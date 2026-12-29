// A small markdown renderer that only ever makes text nodes: nothing in the file can become HTML.
import {h, add} from './lib.js';

function inline(text) {
  const out = [], re = /(`[^`]+`)|(\*\*[^*]+\*\*)|(\*[^*\s][^*]*\*)|\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)/g;
  let at = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > at) out.push(text.slice(at, m.index));
    if (m[1]) out.push(h('code', {}, m[1].slice(1, -1)));
    else if (m[2]) out.push(h('strong', {}, inline(m[2].slice(2, -2))));
    else if (m[3]) out.push(h('em', {}, inline(m[3].slice(1, -1))));
    else out.push(h('a', {href: m[5], rel: 'noreferrer'}, m[4]));
    at = re.lastIndex;
  }
  if (at < text.length) out.push(text.slice(at));
  return out;
}

export function markdown(src) {
  const root = h('div', {cls: 'md'}), lines = src.replace(/\r/g, '').split('\n');
  let i = 0;
  while (i < lines.length) {
    const l = lines[i];
    let m;
    if (!l.trim()) { i++; continue; }
    if ((m = l.match(/^```/))) {
      const buf = [];
      for (i++; i < lines.length && !/^```/.test(lines[i]); i++) buf.push(lines[i]);
      i++;
      add(root, h('pre', {}, h('code', {}, buf.join('\n'))));
    } else if ((m = l.match(/^(#{1,4})\s+(.*)/))) {
      add(root, h('h' + m[1].length, {}, inline(m[2])));
      i++;
    } else if (/^\|/.test(l) && /^\|[\s:|-]+\|?\s*$/.test(lines[i + 1] || '')) {
      const cells = r => r.trim().replace(/^\||\|$/g, '').split('|').map(c => c.trim());
      const head = cells(l), rows = [];
      for (i += 2; i < lines.length && /^\|/.test(lines[i]); i++) rows.push(cells(lines[i]));
      add(root, h('div', {cls: 'scroll-x'}, h('table', {}, h('thead', {}, h('tr', {}, head.map(c => h('th', {}, inline(c))))),
        h('tbody', {}, rows.map(r => h('tr', {}, r.map(c => h('td', {}, inline(c)))))))));
    } else if (/^\s*([-*]|\d+\.)\s+/.test(l)) {
      const ordered = /^\s*\d+\./.test(l), items = [];
      while (i < lines.length && lines[i].trim() && (/^\s*([-*]|\d+\.)\s+/.test(lines[i]) || /^\s+\S/.test(lines[i]))) {
        if (/^\s*([-*]|\d+\.)\s+/.test(lines[i])) items.push(lines[i].replace(/^\s*([-*]|\d+\.)\s+/, ''));
        else items[items.length - 1] += ' ' + lines[i].trim();
        i++;
      }
      add(root, h(ordered ? 'ol' : 'ul', {}, items.map(t => {
        const box = t.match(/^\[( |x)\]\s+(.*)/);
        return box ? h('li', {cls: 'box-li'}, h('i', {cls: 'tickbox'}), h('span', {}, inline(box[2]))) : h('li', {}, inline(t));
      })));
    } else if (/^>\s?/.test(l)) {
      const buf = [];
      for (; i < lines.length && /^>\s?/.test(lines[i]); i++) buf.push(lines[i].replace(/^>\s?/, ''));
      add(root, h('blockquote', {}, inline(buf.join(' '))));
    } else {
      const buf = [];
      for (; i < lines.length && lines[i].trim() && !/^(#{1,4}\s|```|\||\s*[-*]\s|\s*\d+\.\s|>)/.test(lines[i]); i++) buf.push(lines[i].trim());
      if (!buf.length) { buf.push(lines[i]); i++; }
      add(root, h('p', {}, inline(buf.join(' '))));
    }
  }
  return root;
}
