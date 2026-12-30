import { defineConfig } from 'vite';
import { createHash } from 'node:crypto';
import { fileURLToPath } from 'node:url';
const target=process.env.BAKEVISION_BACKEND_URL || 'http://127.0.0.1:8000';
const project=createHash('sha256').update(fileURLToPath(new URL('..',import.meta.url)).replaceAll('\\','/').replace(/\/$/,'').toLowerCase()).digest('hex');
export default defineConfig({
  plugins:[{name:'bakevision-launcher-probe',configureServer(server){
    server.middlewares.use((req,res,next)=>{
      if(req.url?.split('?')[0]!=='/__bakevision_launcher.json')return next();
      res.setHeader('Content-Type','application/json');res.setHeader('Cache-Control','no-store');
      res.end(JSON.stringify({application:'BAKEVISION Vite',project,api_target:target}));
    });
  }}],
  server:{port:5174,strictPort:true,proxy:{'/api':target}}
});
