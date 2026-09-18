/* 骨架叠加:插值 + 二分查帧 + rAF 重画。页面里 <script src="/skel.js"></script>。
 *
 * 这套是从标注台(label_ui.html)抽出来的,那边修过卡顿,原理写在各函数上。
 * **标注台里目前还有一份同样的拷贝**(lerpPose / nearestIdx / 单人画法),
 * 这次没去动它 —— 标注台不在这次改动的范围里,改它要多担一份把标注弄坏的风险。
 * 下次有人动标注台的骨架代码,顺手切到这个文件,别让两份各自演化。
 */
(function(){

  // 在相邻两个姿态帧之间线性插值。**数据本身是抽样的**:多人骨架按
  // stride=4 采样,30fps 的视频只有 7.5 个姿态/秒 —— 就算每帧重画,
  // 骨架也是一跳一跳的。插值把中间补上。
  // 置信度取两端的较小值(宁可不画,也不要画出一条插出来的假肢)。
  function lerpPose(frames, pts, fi, maxGap){
    if (!frames || !frames.length) return null;
    var k = nearestIdx(frames, fi);
    if (k < 0) return null;
    var j = (frames[k] <= fi) ? k + 1 : k - 1;      // 另一端
    if (j < 0 || j >= frames.length){
      return Math.abs(frames[k] - fi) <= maxGap ? pts[k] : null;
    }
    var lo = Math.min(k, j), hi = Math.max(k, j);
    var f0 = frames[lo], f1 = frames[hi];
    if (fi < f0 || fi > f1 || f1 === f0){
      return Math.abs(frames[k] - fi) <= maxGap ? pts[k] : null;
    }
    if (f1 - f0 > maxGap) return Math.abs(frames[k] - fi) <= maxGap ? pts[k] : null;
    var w = (fi - f0) / (f1 - f0);
    var A = pts[lo], B = pts[hi], out = new Array(A.length);
    for (var m = 0; m < A.length; m++){
      out[m] = [A[m][0] + (B[m][0] - A[m][0]) * w,
                A[m][1] + (B[m][1] - A[m][1]) * w,
                Math.min(A[m][2], B[m][2])];
    }
    return out;
  }

  // arr 递增。返回离 v 最近的下标,-1 表示空。
  // **二分,不线性扫** —— 长视频几千帧,每次重画都全扫一遍会明显拖慢。
  function nearestIdx(arr, v){
    if (!arr || !arr.length) return -1;
    var lo = 0, hi = arr.length - 1;
    if (v <= arr[0]) return 0;
    if (v >= arr[hi]) return hi;
    while (lo + 1 < hi){
      var mid = (lo + hi) >> 1;
      if (arr[mid] <= v) lo = mid; else hi = mid;
    }
    return (v - arr[lo] <= arr[hi] - v) ? lo : hi;
  }

  // 单人骨架画到 canvas 上。canvas 的像素尺寸跟着视频原始分辨率走,
  // CSS 负责缩放 —— 这样关键点坐标(原始像素)直接用,不用换算。
  function draw(canvas, video, KP, show){
    if (!canvas || !video) return;
    var W = video.videoWidth, H = video.videoHeight;
    if (!W || !H) return;
    if (canvas.width !== W || canvas.height !== H){ canvas.width = W; canvas.height = H; }
    var g = canvas.getContext('2d');
    g.clearRect(0, 0, W, H);
    if (show === false || !KP) return;
    var fps = KP.fps || 30;
    var fi = video.currentTime * fps;               // 不取整,插值要用小数帧
    var P = lerpPose(KP.frames, KP.pts, fi, Math.max(4, fps * 0.3));
    if (!P) return;
    var ms = KP.min_score;
    g.lineWidth = Math.max(2, W / 400); g.strokeStyle = '#31d158';
    KP.bones.forEach(function(b){
      var a = P[b[0]], z = P[b[1]];
      if (a[2] < ms || z[2] < ms) return;
      g.beginPath(); g.moveTo(a[0], a[1]); g.lineTo(z[0], z[1]); g.stroke();
    });
    g.fillStyle = '#ff3b30';
    P.forEach(function(pt){
      if (pt[2] < ms) return;
      g.beginPath(); g.arc(pt[0], pt[1], Math.max(3, W / 300), 0, 6.283); g.fill();
    });
  }

  // 把重画挂到视频事件上。
  // **播放时用 requestAnimationFrame,不靠 timeupdate** —— timeupdate
  // 浏览器只按约 4 次/秒触发,而视频是 25~60fps,骨架会一顿一顿的。
  // rAF 跟着屏幕刷新走,暂停时停掉,不浪费。
  function bind(video, redraw){
    var raf = null;
    function loop(){
      redraw();
      raf = (!video.paused && !video.ended) ? requestAnimationFrame(loop) : null;
    }
    function start(){ if (raf === null) raf = requestAnimationFrame(loop); }
    function stop(){
      if (raf !== null){ cancelAnimationFrame(raf); raf = null; }
      redraw();              // 停下时补画一帧,保证画面是当前时刻的
    }
    video.addEventListener('play', start);
    video.addEventListener('playing', start);
    video.addEventListener('pause', stop);
    video.addEventListener('ended', stop);
    video.addEventListener('seeked', redraw);
    video.addEventListener('loadedmetadata', redraw);
  }

  window.SKEL = {lerpPose: lerpPose, nearestIdx: nearestIdx, draw: draw, bind: bind};
})();
