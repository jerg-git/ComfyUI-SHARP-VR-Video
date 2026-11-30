// Test actual registration hooks using a minimal LiteGraph-compatible mock.
const fs = require('fs'), vm = require('vm'), assert = require('assert'), path = require('path');
const root = path.join(__dirname, '..');
const source = fs.readFileSync(path.join(root, 'web/gaussian_preview.js'), 'utf8').replace(/^import .*;$/m, '').replace('import.meta.url', '"/extensions/SHARP/gaussian_preview.js"');
let ext;
vm.runInNewContext(source, {app:{registerExtension(x){ext=x;}}, console, queueMicrotask});
const sample = JSON.parse(fs.readFileSync(path.join(root, 'workflow/sharp-vr-video-batch-audio-sample.json'))).nodes.find(n=>n.type==='SharpVRVideoBatch');
const names = Object.keys(sample.widgets_values_named);
class Node {
  constructor(){this.widgets=names.map(name=>({name, value:sample.widgets_values_named[name],options:{}}));this.inputs=[];this.size=[520,640];}
  addWidget(type,name,value,callback,options){const w={type,name,value,callback,options};this.widgets.push(w);return w;}
  computeSize(){return [520,640];}
  setSize(size){this.size=size;}
  onConfigure(info){if(Array.isArray(info.widgets_values))info.widgets_values.forEach((v,i)=>{if(this.widgets[i])this.widgets[i].value=v;});}
}
(async()=>{
 await ext.beforeRegisterNodeDef(Node,{name:'SharpVRVideoBatch'},{});
 const make=()=>{let n=new Node();n.onNodeCreated();return n;};
 const widget=n=>n.widgets.find(w=>w.name==='stabilization_strength');
 let n=make();assert.equal(widget(n).label,'Temporal Detail Stabilization');assert.strictEqual(widget(n).value,true);
 n.onConfigure({widgets_values:sample.widgets_values.slice(0,19)});assert.strictEqual(widget(n).value,false);
 for(const [v,expected] of [[false,false],[true,true],[0,false],[50,true],[100,true]]){
   n=make();const values=sample.widgets_values.slice();values[values.length-1]=v;n.onConfigure({widgets_values:values});assert.strictEqual(widget(n).value,expected);
 }
 n=make();n.onConfigure({widgets_values:sample.widgets_values,widgets_values_named:sample.widgets_values_named});assert.strictEqual(widget(n).value,true);
 n=make();n.onConfigure({widgets_values:sample.widgets_values.slice(0,-1),widgets_values_named:{stabilization_strength:false}});assert.strictEqual(widget(n).value,false);
 assert.strictEqual(sample.widgets_values_named.stabilization_strength,true);assert.strictEqual(sample.widgets_values.at(-1),true);
 console.log('Release widget: On for new/sample, saved Off/On and numeric strengths preserved, legacy missing Off; label and identifier passed');
})().catch(e=>{console.error(e);process.exit(1);});
