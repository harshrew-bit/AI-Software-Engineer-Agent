import { useEffect, useRef, useState } from 'react';

const VERT = `
attribute vec2 a_pos;
void main() { gl_Position = vec4(a_pos, 0.0, 1.0); }
`;

const FRAG = `

// Silk light ribbons
precision highp float;

uniform vec2  u_resolution;
uniform float u_time;
uniform float u_speed;
uniform float u_intensity;

void main() {
  vec2 p = (2.0 * gl_FragCoord.xy - u_resolution) / u_resolution.y;
  float t = u_time * u_speed * 0.25;
  float px = 2.0 / u_resolution.y;

  vec3 glow = vec3(0.0);
  for (int i = 0; i < 26; i++) {
    float k = float(i) / 25.0;
    float y = -0.5
      + 0.30 * sin(p.x * 1.1 + k * 2.2 + t)
      + 0.15 * sin(p.x * 2.3 - k * 3.1 - t * 0.7)
      + (k - 0.5) * 0.75 * sin(p.x * 0.8 + 0.7 + t * 0.5);
    float d = abs(p.y - y);
    vec3 tint = mix(vec3(0.84, 0.88, 0.93), vec3(0.43, 0.67, 0.85), k);
    float line = exp(-pow(d / max(0.0035, px), 2.0)) * 0.50;
    float halo = exp(-pow(d / 0.045, 2.0)) * 0.035;
    glow += (line + halo) * tint;
  }

  vec3 col = vec3(0.027, 0.031, 0.040) + glow * u_intensity;
  gl_FragColor = vec4(col, 1.0);
}
`;

const FALLBACK = '#07080A';

interface Props {
  intensity?: number;
  speed?: number;
}

export function LiquidTitaniumBackground({ intensity = 1, speed = 1 }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const settings = useRef({ intensity, speed });
  const redraw = useRef<() => void>(() => {});
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    settings.current = { intensity, speed };
    redraw.current();
  }, [intensity, speed]);

  useEffect(() => {
    const canvas = canvasRef.current;
    const gl = canvas?.getContext('webgl', { antialias: false });
    if (!canvas || !gl) {
      setFailed(true);
      return;
    }

    const compile = (type: number, source: string) => {
      const shader = gl.createShader(type)!;
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
        console.error(gl.getShaderInfoLog(shader));
      }
      return shader;
    };

    const program = gl.createProgram()!;
    gl.attachShader(program, compile(gl.VERTEX_SHADER, VERT));
    gl.attachShader(program, compile(gl.FRAGMENT_SHADER, FRAG));
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
      setFailed(true);
      return;
    }
    gl.useProgram(program);

    const buffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
    const position = gl.getAttribLocation(program, 'a_pos');
    gl.enableVertexAttribArray(position);
    gl.vertexAttribPointer(position, 2, gl.FLOAT, false, 0, 0);

    const uResolution = gl.getUniformLocation(program, 'u_resolution');
    const uTime = gl.getUniformLocation(program, 'u_time');
    const uSpeed = gl.getUniformLocation(program, 'u_speed');
    const uIntensity = gl.getUniformLocation(program, 'u_intensity');

    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    let frame = 0;
    let seconds = 0;

    const draw = () => {
      gl.uniform2f(uResolution, canvas.width, canvas.height);
      gl.uniform1f(uTime, seconds);
      gl.uniform1f(uSpeed, settings.current.speed);
      gl.uniform1f(uIntensity, settings.current.intensity);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    };
    redraw.current = draw;

    const resize = () => {
      const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
      canvas.width = Math.round(window.innerWidth * dpr);
      canvas.height = Math.round(window.innerHeight * dpr);
      gl.viewport(0, 0, canvas.width, canvas.height);
      draw();
    };

    const loop = (now: number) => {
      seconds = now / 1000;
      draw();
      frame = requestAnimationFrame(loop);
    };

    const start = () => {
      cancelAnimationFrame(frame);
      if (!reduced && !document.hidden) frame = requestAnimationFrame(loop);
    };

    const onLost = (event: Event) => {
      event.preventDefault();
      cancelAnimationFrame(frame);
      setFailed(true);
    };

    resize();
    start();
    window.addEventListener('resize', resize);
    document.addEventListener('visibilitychange', start);
    canvas.addEventListener('webglcontextlost', onLost);

    return () => {
      cancelAnimationFrame(frame);
      window.removeEventListener('resize', resize);
      document.removeEventListener('visibilitychange', start);
      canvas.removeEventListener('webglcontextlost', onLost);
      gl.deleteBuffer(buffer);
      gl.deleteProgram(program);
    };
  }, []);

  return (
    <div
      aria-hidden="true"
      className="fixed inset-0 z-0 pointer-events-none"
      style={{ background: FALLBACK }}
    >
      {!failed && <canvas ref={canvasRef} className="w-full h-full block" />}
    </div>
  );
}

export default LiquidTitaniumBackground;
