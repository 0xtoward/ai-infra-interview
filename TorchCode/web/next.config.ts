import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // 把 Turbopack 工作区根钉死在本目录(web)。否则它会沿父目录找到仓库根的
  // package-lock.json(codeburn 等)误判为根,把 node_modules 解析到错地方
  // → 报 "Can't resolve 'tailwindcss'"。
  turbopack: {
    root: __dirname,
  },
};

export default nextConfig;
