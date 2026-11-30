// Test the exact persistent worker source without browser/GPU dependencies.
const fs=require('fs'),vm=require('vm'),assert=require('assert');
const js=fs.readFileSync(require('path').join(__dirname,'../web/js/gsplat-bundle.js'),'utf8');
const precise=js.slice(js.indexOf('  function sharpPreciseSort('),js.indexOf('  // Keep the precise sort implementation'));
const factory=js.slice(js.indexOf('  function sharpPersistentSortWorker()'),js.indexOf('  var lt = class'));
let captured;
const ctx={Blob:class{constructor(parts){captured=parts.join('')}},URL:{createObjectURL(){return 'fake'},revokeObjectURL(){}},Worker:class{},Float32Array,Float64Array,Uint32Array,Number,Error};
vm.createContext(ctx);vm.runInContext(precise+factory+'\nsharpPersistentSortWorker();',ctx);
let replies=[];const worker={self:{postMessage(m){replies.push(m)}},Float32Array,Float64Array,Uint32Array,Number,Error};vm.createContext(worker);vm.runInContext(captured,worker);
const view=[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1];
const transforms=Float32Array.from([...view,0,0,0,0]);
function data(zs){return {positions:Float32Array.from(zs.flatMap(z=>[0,0,z])),transforms,transformIndices:new Uint32Array(zs.length),vertexCount:zs.length}}
worker.self.onmessage({data:{generation:7,sortData:data([3,1,1,2]),view}});
worker.self.onmessage({data:{generation:8,sortData:data([-1,4,0]),view}});
assert.deepStrictEqual(Array.from(replies[0].depthIndex),[1,2,3,0]);assert.strictEqual(replies[0].generation,7);
assert.deepStrictEqual(Array.from(replies[1].depthIndex),[0,2,1]);assert.strictEqual(replies[1].generation,8);
worker.self.onmessage({data:{generation:9,sortData:data([1]),view:[0]}});assert.strictEqual(replies[2].generation,9);assert(replies[2].error);
// Compare original sorter on same input after parallel translation in x.
const shifted=view.slice();shifted[12]=.03;
worker.self.onmessage({data:{generation:10,sortData:data([3,1,1,2]),view:shifted}});assert.deepStrictEqual(Array.from(replies[3].depthIndex),[1,2,3,0]);
console.log('Persistent precise worker: stable tie order, new geometry/count, generation, error and parallel translation passed');
