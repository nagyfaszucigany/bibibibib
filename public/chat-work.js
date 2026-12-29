(function(){
  "use strict";

  function initSidebarBack(){
    var sbHdr = document.querySelector("#sidebar .sb-hdr");
    if(sbHdr && !document.getElementById("btn-sb-back")){
      var backBtn = document.createElement("button");
      backBtn.id = "btn-sb-back";
      backBtn.type = "button";
      backBtn.className = "sb-hdr-back";
      backBtn.setAttribute("aria-label", "Oldalsáv bezárása");
      backBtn.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="m15 18-6-6 6-6"/></svg>';
      backBtn.addEventListener("click", function(){
        if(typeof window.closeSB === "function") window.closeSB();
      });
      sbHdr.insertBefore(backBtn, sbHdr.firstChild);
    }
  }

  window.chatWorkEvent = function(){};

  if(document.readyState === "loading"){
    document.addEventListener("DOMContentLoaded", initSidebarBack);
  } else {
    initSidebarBack();
  }
})();
