// Optional isolated browser verification. Production dev config is unchanged.
import {fileURLToPath} from 'node:url';
export default {
  root:fileURLToPath(new URL('../../../frontend/',import.meta.url)),
  server:{host:'127.0.0.1',port:5175,strictPort:true,proxy:{'/api':'http://127.0.0.1:8002'}},
};
