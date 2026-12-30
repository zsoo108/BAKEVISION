const fs=require('fs'),vm=require('vm'),assert=require('assert');
const source=fs.readFileSync('tools/tray_labeler/app.generated.test.js','utf8');
const valid=source.slice(source.indexOf('function validBox('),source.indexOf('function setMode('));
const start=source.indexOf('const clamp='),end=source.indexOf("$('overlay').onpointerdown");
let bounds={left:10,top:20,width:600,height:400};const context={Number,Math,$:()=>({getBoundingClientRect:()=>bounds})};vm.createContext(context);vm.runInContext(valid+'\n'+source.slice(start,end),context);
assert(context.validBox({class_id:0,x:.5,y:.5,w:.4,h:.4}));assert(context.validBox({class_id:19,x:.5,y:.5,w:.4,h:.4}));assert(!context.validBox({class_id:20,x:.5,y:.5,w:.4,h:.4}));assert(!context.validBox({class_id:1,x:.99,y:.5,w:.4,h:.4}));
let p=context.position({clientX:160,clientY:120});assert(p.x===.25&&p.y===.25);bounds={left:10,top:20,width:300,height:200};p=context.position({clientX:85,clientY:70});assert(p.x===.25&&p.y===.25);
const report={checks:6,all_passed:true,scope:'Pure JavaScript coordinate/class checks using mock element bounds; NOT actual browser/mouse validation'};fs.writeFileSync('tools/tray_labeler/js_math_tests.json',JSON.stringify(report,null,2));console.log(report);
