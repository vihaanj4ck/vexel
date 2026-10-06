"use client";

import { useEffect, useRef, useState } from "react";

type Props = {
  horizonColor?: string;
  waveColor?: string;
  crestColor?: string;
  speed?: number;
  /** Number of wave octaves (2–5). */
  detail?: number;
  opacity?: number;
  mouseInteraction?: boolean;
  parallaxStrength?: number;
  grain?: number;
};

function hexToRgb(hex: string): [number, number, number] {
  const h = hex.replace("#", "");
  const n = parseInt(h.length === 3 ? h.replace(/./g, "$&$&") : h, 16);
  return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
}

/**
 * Single fixed ambient WebGL background. Falls back to a static CSS gradient
 * when WebGL is unavailable or the user prefers reduced motion.
 */
export function GradientWaves({
  horizonColor = "#061a15",
  waveColor = "#087f5b",
  crestColor = "#9ff5cf",
  speed = 0.25,
  detail = 3,
  opacity = 0.3,
  mouseInteraction = true,
  parallaxStrength = 0.06,
  grain = 0.03,
}: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [webglOk, setWebglOk] = useState(true);

  useEffect(() => {
    const canvas = canvasRef.current;
    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const gl = canvas && !reduced ? canvas.getContext("webgl", { alpha: true, antialias: false }) : null;
    if (!canvas || !gl) {
      setWebglOk(false);
      return;
    }

    const octaves = Math.min(5, Math.max(2, Math.round(detail)));
    const vert = `
      attribute vec2 a;
      varying vec2 vUv;
      void main(){ vUv=a*0.5+0.5; gl_Position=vec4(a,0.,1.); }
    `;
    const frag = `
      precision mediump float;
      varying vec2 vUv;
      uniform float uTime;
      uniform vec2 uMouse;
      uniform vec3 uHorizon;
      uniform vec3 uWave;
      uniform vec3 uCrest;
      uniform float uGrain;
      float hash(vec2 p){ return fract(sin(dot(p, vec2(127.1,311.7)))*43758.5453); }
      void main(){
        vec2 uv = vUv;
        uv.x += (uMouse.x - 0.5) * 0.08;
        float wave = 0.0;
        for(float i=1.; i<${octaves + 1}.; i++){
          wave += sin((uv.x * 5. + uTime * 0.4) * i + uv.y * 3.) * (0.07 / i);
        }
        float h = 1.0 - uv.y + wave;
        vec3 col = mix(uHorizon, uWave, smoothstep(0.35, 0.95, h));
        col = mix(col, uCrest, smoothstep(0.85, 1.2, h) * 0.25);
        col += (hash(uv * 400. + uTime) - 0.5) * uGrain;
        gl_FragColor = vec4(col, 1.0);
      }
    `;

    const compile = (type: number, src: string) => {
      const s = gl.createShader(type)!;
      gl.shaderSource(s, src);
      gl.compileShader(s);
      return s;
    };
    const prog = gl.createProgram()!;
    gl.attachShader(prog, compile(gl.VERTEX_SHADER, vert));
    gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, frag));
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      setWebglOk(false);
      return;
    }
    gl.useProgram(prog);

    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(
      gl.ARRAY_BUFFER,
      new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]),
      gl.STATIC_DRAW,
    );
    const loc = gl.getAttribLocation(prog, "a");
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);

    const uTime = gl.getUniformLocation(prog, "uTime");
    const uMouse = gl.getUniformLocation(prog, "uMouse");
    gl.uniform3fv(gl.getUniformLocation(prog, "uHorizon"), hexToRgb(horizonColor));
    gl.uniform3fv(gl.getUniformLocation(prog, "uWave"), hexToRgb(waveColor));
    gl.uniform3fv(gl.getUniformLocation(prog, "uCrest"), hexToRgb(crestColor));
    gl.uniform1f(gl.getUniformLocation(prog, "uGrain"), grain);

    const mouse = { x: 0.5, y: 0.5 };
    const onMove = (e: PointerEvent) => {
      mouse.x = e.clientX / window.innerWidth;
      mouse.y = e.clientY / window.innerHeight;
    };
    if (mouseInteraction) window.addEventListener("pointermove", onMove);

    const resize = () => {
      const dpr = Math.min(window.devicePixelRatio || 1, 1.25);
      canvas.width = Math.floor(canvas.clientWidth * dpr);
      canvas.height = Math.floor(canvas.clientHeight * dpr);
      gl.viewport(0, 0, canvas.width, canvas.height);
    };
    resize();
    window.addEventListener("resize", resize);

    let raf = 0;
    const start = performance.now();
    const loop = (t: number) => {
      raf = requestAnimationFrame(loop);
      if (document.visibilityState !== "visible") return;
      gl.uniform1f(uTime, ((t - start) / 1000) * speed);
      gl.uniform2f(
        uMouse,
        0.5 + (mouse.x - 0.5) * parallaxStrength * 10,
        0.5 + (mouse.y - 0.5) * parallaxStrength * 10,
      );
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    };
    raf = requestAnimationFrame(loop);

    return () => {
      cancelAnimationFrame(raf);
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("resize", resize);
      gl.deleteProgram(prog);
    };
  }, [crestColor, detail, grain, horizonColor, mouseInteraction, parallaxStrength, speed, waveColor]);

  return (
    <div aria-hidden className="pointer-events-none fixed inset-0 -z-10 bg-canvas">
      {webglOk ? (
        <canvas ref={canvasRef} className="h-full w-full" style={{ opacity }} />
      ) : (
        <div
          className="h-full w-full"
          style={{
            opacity,
            background: `radial-gradient(120% 70% at 50% 110%, ${waveColor} 0%, ${horizonColor} 55%, transparent 100%)`,
          }}
        />
      )}
      <div className="absolute inset-0 bg-gradient-to-b from-canvas/80 via-canvas/30 to-canvas/60" />
    </div>
  );
}
